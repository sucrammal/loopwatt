"""Asynchronous chunked inference for lerobot-rollout: run the policy off the control thread.

Why this exists. LeRobot ships two inference engines. `SyncInferenceEngine` runs the policy inline
("no background thread"), so a 339 ms inference blocks the 30 Hz control loop and the arm holds its
last command for 11 ticks -- the sync cycle is T_a*dt + L, not T_a*dt, which is why DP K=8 ran the
loop at 18.9 Hz instead of 30. `RTCInferenceEngine` is asynchronous but gated behind
`policy.supports_rtc()`, which only the flow-matching VLAs implement; Diffusion and ACT both
inherit `return False`.

What overlap does and does not buy. Running inference off the control thread removes the freeze. It
does **not** make actions fresher: an action is still computed from an observation L old and then
executed over the following T_a ticks, exactly as under sync. The benefit is the stall, not the
staleness. Getting that wrong is what broke the first version of this file (see below).

Splice, do not append. When a chunk lands, it must *replace* the buffer, and its first `d` actions
-- the ones for ticks that elapsed during inference -- must be discarded:

    d = ceil(L / dt)            ticks that passed while the policy was thinking
    buffer := chunk[d : d+T_a]  what is still in the future

The first version appended each chunk behind the remainder of the previous one and kept the buffer
permanently full, so every action waited a full buffer depth before being sent. Measured on the AGX
at TensorRT K=16 that was 171/769/1040 ms of action staleness (min/med/max) against the 129/379/629
that sync would give -- twice as stale as the engine it replaced. On hardware the arm tracked fine
through the slow approach and then oscillated violently once it was carrying the peg, which is what
a half-second of delay does to a fast trajectory. Cadence and stall counts were perfect throughout;
they are blind to this. Hence `stale_*` in `summary()` and the equivalence check in `--selftest`.

The slice above is exactly the proposal's feasibility constraint. `chunk[d : d+T_a]` has to exist,
so `T_a + d <= horizon - (n_obs_steps - 1)`, and the chunk has to land before the buffer drains, so
`L <= T_a*dt`.

Deliberately not RTC. RTC's guided mode computes its prefix correction by autograd through the
denoiser, which costs a backward pass per denoising step and cannot run on a TensorRT engine. Plain
splicing needs no gradients, so this composes with runtime/trt_unet.py. What we give up is the
smoothing of the seam between consecutive chunks; `splice_jump_*` measures that seam instead.

Offline, no robot and no cameras:

    python runtime/async_engine.py <ckpt> --selftest     # correctness: splice == sync, exactly
    python runtime/async_engine.py <ckpt> --ticks 300    # cadence + staleness, sync vs async
"""

import argparse
import csv
import logging
import math
import statistics
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.policies.utils import populate_queues, prepare_observation_for_inference  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_IMAGES  # noqa: E402
from lerobot.utils.robot_utils import precise_sleep  # noqa: E402

# LeRobot moved the inference engines between the version pinned in ~/lw310 on the Jetson (top-level
# `lerobot.inference`) and the newer checkout this was developed against (`lerobot.rollout.
# inference`). The contract is identical in both -- the same five abstract members, the same
# SyncInferenceEngine signature, and the same create_inference_engine call site -- so support both
# layouts. The older layout also routes get_action through inference/dispatch.py, whose extra hooks
# (dispatch_allowed, acknowledge_hold, record_dispatch) all have permissive base-class defaults.
try:
    from lerobot.rollout.inference.base import InferenceEngine  # noqa: E402
    from lerobot.rollout.inference.factory import InferenceEngineConfig  # noqa: E402
    from lerobot.rollout.inference.sync import SyncInferenceEngine  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - depends on the installed LeRobot
    from lerobot.inference import (  # noqa: E402
        InferenceEngine,
        InferenceEngineConfig,
        SyncInferenceEngine,
    )

logger = logging.getLogger(__name__)


def prepare_chunk_batch(policy, observation: dict) -> dict:
    """Everything ``select_action`` does before ``predict_action_chunk``, and nothing it does after.

    Skipping this was not optional. For Diffusion, select_action pops the ``action`` key -- which
    the preprocessor leaves set to None -- and stacks the per-camera tensors into ``OBS_IMAGES``
    *before* populating the observation queues, with a comment in LeRobot noting the order matters.
    Calling populate_queues on the raw batch instead puts None into the ACTION queue and
    predict_action_chunk dies in torch.stack.

    ACT keeps a plain ``_action_queue`` deque rather than a ``_queues`` dict, has no observation
    history, and builds its own image list inside predict_action_chunk, so it takes the
    preprocessed batch unchanged.
    """
    queues = getattr(policy, "_queues", None)
    if not isinstance(queues, dict):
        return observation
    batch = dict(observation)
    batch.pop(ACTION, None)
    if policy.config.image_features:
        batch[OBS_IMAGES] = torch.stack([batch[k] for k in policy.config.image_features], dim=-4)
    policy._queues = populate_queues(queues, batch)
    return batch


# No `from __future__ import annotations` here on purpose: draccus resolves the dataclass field
# annotations below at runtime, and deferring them is the trap that broke the py3.10 rollout fixes
# (jetson/py310_fix.py). PEP 604 unions work natively on 3.10 anyway.


@InferenceEngineConfig.register_subclass("asyncchunk")
@dataclass
class AsyncChunkInferenceConfig(InferenceEngineConfig):
    """Overlap chunked inference with execution. Select with ``--inference.type=asyncchunk``."""

    # T_a: how many actions are committed from each chunk before the next one replaces it.
    # 0 means the checkpoint's own n_action_steps.
    execution_horizon: int = 0
    # Extra ticks of buffer to keep in hand when deciding to re-plan. On the AGX at TensorRT K=16
    # the buffer bottomed out at 0-1 actions with no margin, surviving only because the latency
    # spread was 10 ms; one thermal event or camera hiccup would have starved it. Each tick of
    # margin re-plans slightly sooner, which costs inferences (and so energy) and makes actions
    # slightly fresher.
    safety_margin: int = 2
    # Where to write the per-chunk trace. Empty means no CSV.
    metrics_path: str = ""


class AsyncChunkInferenceEngine(InferenceEngine):
    """Chunked inference on a worker thread, spliced by inference delay on arrival."""

    def __init__(
        self,
        policy,
        preprocessor,
        postprocessor,
        dataset_features: dict,
        ordered_action_keys: list,
        task: str,
        device: str | None,
        robot_type: str,
        fps: float = 30.0,
        execution_horizon: int = 0,
        safety_margin: int = 2,
        metrics_path: str = "",
    ) -> None:
        super().__init__(task=task)
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._dataset_features = dataset_features
        self._ordered_action_keys = ordered_action_keys
        self._device = torch.device(device or "cpu")
        self._robot_type = robot_type
        self._fps = float(fps)
        self._dt = 1.0 / self._fps
        self._metrics_path = metrics_path
        self._margin = max(0, int(safety_margin))

        cfg = policy.config
        self._t_a = int(execution_horizon) or int(getattr(cfg, "n_action_steps", 1) or 1)
        self._chunk_len = self._widen_chunk(cfg)

        self._buf: deque = deque()
        self._lock = threading.Lock()
        self._obs_lock = threading.Lock()
        self._policy_lock = threading.Lock()
        self._latest_obs = None
        self._latest_obs_t = 0.0
        self._wake = threading.Event()
        self._shutdown = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed = False

        self._t0 = time.perf_counter()
        self._chunks: list[tuple] = []  # (t_rel_s, L_ms, d, kept, depth_on_arrival)
        self._staleness: list = []
        self._splice_jump: list = []
        self._last_sent = None
        self._pops = 0
        self._starved = 0
        self._starved_startup = 0
        self._has_popped = False
        self._min_depth: int | None = None
        # Recent inference delays. The trigger uses the worst of them, not the last one: a single
        # fast chunk must not talk the engine into cutting its margin.
        self._recent_d: deque = deque(maxlen=8)

        logger.info(
            "AsyncChunkInferenceEngine: T_a=%d, chunk=%d, fps=%.1f, device=%s",
            self._t_a,
            self._chunk_len,
            self._fps,
            self._device,
        )

    def _widen_chunk(self, cfg) -> int:
        """Ask the policy for every action the horizon can supply, so the splice has room.

        Diffusion's generate_actions returns `actions[:, n_obs_steps-1 : n_obs_steps-1 +
        n_action_steps]`, i.e. only n_action_steps actions starting at the current observation. A
        splice at [d : d+T_a] needs T_a + d of them, so n_action_steps is raised to the most the
        horizon allows. Over-requesting is free -- the sampler produces the whole horizon either
        way and the extra is a slice -- and nothing else here reads n_action_steps, since the
        policy's own action queue goes unused. ACT's predict_action_chunk already returns the full
        chunk_size and needs no adjustment.
        """
        horizon = getattr(cfg, "horizon", None)
        if horizon is None:
            return int(getattr(cfg, "chunk_size", self._t_a))
        usable = int(horizon) - (int(getattr(cfg, "n_obs_steps", 1)) - 1)
        if self._t_a > usable:
            raise ValueError(
                f"execution_horizon={self._t_a} exceeds what the checkpoint can supply "
                f"({usable} = horizon {horizon} - (n_obs_steps {cfg.n_obs_steps} - 1)). "
                f"Lower --inference.execution_horizon or retrain with a longer horizon."
            )
        cfg.n_action_steps = usable
        return usable

    # ------------------------------------------------------------------
    # InferenceEngine contract
    # ------------------------------------------------------------------

    @property
    def control_thread_owns_policy(self) -> bool:
        """False: the worker thread owns the policy."""
        return False

    @property
    def supports_text_queries(self) -> bool:
        return False

    @property
    def failed(self) -> bool:
        return self._failed

    def start(self) -> None:
        self._shutdown.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, name="asyncchunk-infer", daemon=True)
        self._thread.start()
        logger.info("AsyncChunkInferenceEngine started (worker thread, T_a=%d)", self._t_a)

    def stop(self) -> None:
        self._shutdown.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                logger.warning("async inference worker did not exit within 10 s")
            self._thread = None
        self._write_metrics()
        logger.info("AsyncChunkInferenceEngine stopped: %s", self.summary())

    def reset(self) -> None:
        """Clear episode state. Holds the policy lock so the worker is not mid-inference."""
        logger.info("Resetting async inference state (policy + processors + buffer)")
        with self._policy_lock:
            with self._lock:
                self._buf.clear()
            with self._obs_lock:
                self._latest_obs = None
            self._policy.reset()
            self._preprocessor.reset()
            self._postprocessor.reset()
            self._last_sent = None
            self._discard_task_change()
        self._wake.set()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        self._wake.set()

    # notify_observation is deliberately NOT overridden. The control loop calls it with
    # `obs_processed`, the output of robot_observation_processor, which is a different shape from
    # the `build_dataset_frame` output get_action receives -- and it is published first on the same
    # tick. Storing both in one slot would let the worker consume the wrong format.

    def get_action(self, obs_frame: dict | None):
        """Pop one buffered action. Returns None when the buffer is empty -- a stalled tick.

        Never touches the policy, so it costs microseconds whatever K is.
        """
        if obs_frame is not None:
            with self._obs_lock:
                self._latest_obs = copy(obs_frame)
                self._latest_obs_t = time.perf_counter()

        with self._lock:
            if self._buf:
                action, task, obs_t = self._buf.popleft()
                # Age of the observation this action came from, at the moment it is sent. Cadence
                # and stall counts say nothing about this, and it is what destabilises the arm.
                self._staleness.append((time.perf_counter() - obs_t) * 1e3)
                self._pops += 1
                self._has_popped = True
                self._last_sent = action
                depth = len(self._buf)
                self._min_depth = depth if self._min_depth is None else min(self._min_depth, depth)
            else:
                self._starved += 1
                if self._has_popped:
                    self._min_depth = 0
                else:
                    self._starved_startup += 1
                action, task = None, None

        self._wake.set()
        if action is None:
            return None
        # Label with the task in force when the chunk was computed, not now.
        self._set_dispatched_task(task)
        return action

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    def _run(self) -> None:
        while not self._shutdown.is_set():
            if self._paused.is_set():
                self._wait()
                continue

            with self._lock:
                depth = len(self._buf)
            # Re-plan so the next chunk lands as the buffer drains: start when the actions left
            # cover the worst recent inference, plus the margin. Triggering earlier only makes
            # actions fresher; later costs stalled ticks.
            if depth > self._trigger_depth():
                self._wait()
                continue

            with self._obs_lock:
                obs, obs_t = self._latest_obs, self._latest_obs_t
            if obs is None:
                self._wait()
                continue

            try:
                chunk, task = self._infer_chunk(obs)
            except Exception:
                logger.exception("async inference worker failed; engine marked failed")
                self._failed = True
                return

            now = time.perf_counter()
            latency = now - obs_t
            d = math.ceil(latency / self._dt)
            self._recent_d.append(d)

            # Discard the actions whose ticks elapsed while the policy was thinking, then REPLACE
            # the buffer. Appending instead would queue this chunk behind a stale one and the
            # delay would compound -- that was the bug that made the arm oscillate.
            keep = chunk[d : d + self._t_a]
            with self._lock:
                depth_on_arrival = len(self._buf)
                if keep and self._last_sent is not None:
                    self._splice_jump.append(
                        (keep[0] - self._last_sent).abs().max().item()
                    )
                self._buf.clear()
                self._buf.extend((a, task, obs_t) for a in keep)
                self._chunks.append(
                    (obs_t - self._t0, latency * 1e3, d, len(keep), depth_on_arrival)
                )

            if not keep:
                logger.warning(
                    "inference delay d=%d consumed the whole %d-action chunk (L=%.0f ms): "
                    "the policy cannot keep up at this T_a",
                    d,
                    len(chunk),
                    latency * 1e3,
                )

    def _trigger_depth(self) -> int:
        """Buffer depth at which to start the next chunk, capped so it cannot exceed T_a."""
        d = max(self._recent_d) if self._recent_d else 1
        return min(self._t_a - 1, d + self._margin)

    def _wait(self) -> None:
        self._wake.clear()
        self._wake.wait(timeout=0.005)

    def _infer_chunk(self, obs_frame: dict):
        """One chunk of postprocessed CPU actions, index 0 being the action for the observation."""
        observation = copy(obs_frame)
        autocast_ctx = (
            torch.autocast(device_type=self._device.type)
            if self._device.type == "cuda" and getattr(self._policy.config, "use_amp", False)
            else nullcontext()
        )
        task, task_changed = self._take_task()
        with self._policy_lock, torch.inference_mode(), autocast_ctx:
            if task_changed:
                logger.info("Task changed to '%s' — dropping precomputed actions", task)
                self._policy.drop_queued_actions()
            observation = prepare_observation_for_inference(observation, self._device, task, self._robot_type)
            observation = self._preprocessor(observation)
            # select_action would do this itself, but it also slices to one action and hides the
            # rest in a queue we cannot splice. Preparing explicitly keeps the observation history
            # semantics identical -- populate_queues fills to maxlen by copying on first use.
            batch = prepare_chunk_batch(self._policy, observation)
            chunk = self._policy.predict_action_chunk(batch)
            # The postprocessor is a stateless unnormalizer, so per-action is safe and matches
            # exactly what the sync engine does to a single action.
            actions = [self._postprocessor(chunk[:, i]).squeeze(0).cpu() for i in range(chunk.shape[1])]
        return actions, task

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        dt_ms = 1000.0 * self._dt
        ticks = self._pops + self._starved
        steady_ticks = ticks - self._starved_startup
        steady_stall = self._starved - self._starved_startup
        lat = [c[1] for c in self._chunks]
        return {
            "ticks": ticks,
            "t_a": self._t_a,
            "chunk_len": self._chunk_len,
            "stall_startup": self._starved_startup,
            "stall_steady": steady_stall,
            "stall_pct": (100.0 * steady_stall / steady_ticks) if steady_ticks else 0.0,
            "slack_ticks_min": self._min_depth if self._min_depth is not None else 0,
            "inferences": len(self._chunks),
            "L_med_ms": statistics.median(lat) if lat else 0.0,
            "L_max_ms": max(lat) if lat else 0.0,
            "d_med": statistics.median([c[2] for c in self._chunks]) if self._chunks else 0,
            "stale_min_ms": min(self._staleness) if self._staleness else 0.0,
            "stale_med_ms": statistics.median(self._staleness) if self._staleness else 0.0,
            "stale_max_ms": max(self._staleness) if self._staleness else 0.0,
            "stale_bound_ms": (statistics.median(lat) if lat else 0.0) + (self._t_a - 1) * dt_ms,
            "splice_jump_med": statistics.median(self._splice_jump) if self._splice_jump else 0.0,
            "splice_jump_max": max(self._splice_jump) if self._splice_jump else 0.0,
        }

    def _write_metrics(self) -> None:
        if not self._metrics_path:
            return
        path = Path(self._metrics_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["obs_t_s", "L_ms", "d_ticks", "kept", "depth_on_arrival"])
            w.writerows([(f"{t:.4f}", f"{lm:.3f}", d, k, dep) for t, lm, d, k, dep in self._chunks])
        logger.info("async inference trace -> %s (%d chunks)", path, len(self._chunks))


def install() -> None:
    """Teach lerobot-rollout how to build this engine. Idempotent.

    create_inference_engine dispatches on isinstance and raises on anything it does not know, so
    registering the config with draccus is necessary but not sufficient. The RTC gate in context.py
    is also an isinstance test against RTCInferenceConfig, so our config sails past
    `supports_rtc()` without the policy having to implement it.
    """
    import lerobot.rollout.context as context

    if getattr(context, "_asyncchunk_installed", False):
        return
    base_create = context.create_inference_engine

    def create_inference_engine(config, **kw):
        if not isinstance(config, AsyncChunkInferenceConfig):
            return base_create(config, **kw)
        return AsyncChunkInferenceEngine(
            policy=kw["policy"],
            preprocessor=kw["preprocessor"],
            postprocessor=kw["postprocessor"],
            dataset_features=kw["dataset_features"],
            ordered_action_keys=kw["ordered_action_keys"],
            task=kw["task"],
            device=kw["device"],
            robot_type=kw["robot_wrapper"].robot_type,
            fps=kw.get("fps", 30.0),
            execution_horizon=config.execution_horizon,
            safety_margin=config.safety_margin,
            metrics_path=config.metrics_path,
        )

    context.create_inference_engine = create_inference_engine
    context._asyncchunk_installed = True


# ----------------------------------------------------------------------
# Offline checks: no robot, no cameras
# ----------------------------------------------------------------------


def _load(policy_path: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg)
    policy.eval()
    # The pipelines were saved with device_processor.device="cuda"; LeRobot moves the policy
    # automatically but not the processors.
    override = {"device_processor": {"device": device}}
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=policy_path, preprocessor_overrides=override, postprocessor_overrides=override
    )
    return cfg, policy, pre, post


def _obs_maker(cfg, seed: int = 0):
    import numpy as np

    feats = cfg.input_features
    state_key = next(k for k in feats if k.endswith("state"))
    state_dim = feats[state_key].shape[0]
    cams = [k for k in feats if "image" in k]
    h, w = feats[cams[0]].shape[1:]
    rng = np.random.default_rng(seed)
    # A coherent stream, not independent noise. Consecutive frames from a real camera are nearly
    # identical, and the splice seam -- the jump between the last action of one chunk and the
    # first of the next -- is only meaningful against observations that actually agree. Under
    # independent noise every chunk is an unrelated trajectory and the seam measures nothing.
    base_state = rng.standard_normal(state_dim).astype("float32")
    base_img = rng.integers(40, 215, (h, w, 3), dtype=np.uint8)
    step = {"i": 0}

    def make():
        step["i"] += 1
        t = step["i"] * 0.01
        obs = {state_key: (base_state + t).astype("float32")}
        jitter = rng.integers(-3, 4, (h, w, 3), dtype=np.int16)  # sensor noise, not a new scene
        frame = np.clip(base_img.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
        for c in cams:
            obs[c] = frame
        return obs

    return make, state_dim, cams, (h, w)


def _build(kind, policy, pre, post, cfg, args, state_dim):
    common = dict(
        policy=policy,
        preprocessor=pre,
        postprocessor=post,
        dataset_features={},
        ordered_action_keys=[f"a{i}" for i in range(state_dim)],
        task="Pick up the peg and insert it into the hole",
        device=args.device,
        robot_type="so100_follower",
    )
    if kind == "sync":
        return SyncInferenceEngine(**common)
    return AsyncChunkInferenceEngine(
        **common,
        fps=args.fps,
        execution_horizon=args.execution_horizon,
        safety_margin=args.safety_margin,
        metrics_path=args.metrics,
    )


def _selftest(cfg, policy, pre, post, args, state_dim) -> int:
    """The splice path must produce exactly the actions the sync engine would send.

    This is the check that was missing when the append-based version shipped: it compares the
    commands themselves, not the cadence. Both paths start from the same observation, so with the
    inference delay forced to zero the two action sequences must be identical, not merely close.
    """
    make_obs, _, _, _ = _obs_maker(cfg, seed=7)
    n_act = int(getattr(cfg, "n_action_steps", 1))
    obs = make_obs()
    dev = torch.device(args.device)
    task = "Pick up the peg and insert it into the hole"

    def prep(o):
        return pre(prepare_observation_for_inference(copy(o), dev, task, "so100_follower"))

    horizon = getattr(cfg, "horizon", None)
    noise = None
    if horizon is not None:  # DDIM sampling is stochastic; pin it so the comparison is exact
        torch.manual_seed(1234)
        noise = torch.randn(1, horizon, cfg.action_feature.shape[0], device=dev)

    # Reference: what the sync engine sends over one chunk.
    policy.reset()
    ref = []
    with torch.inference_mode():
        for i in range(n_act):
            batch = prep(obs if i == 0 else make_obs())
            a = policy.select_action(batch, noise=noise) if noise is not None else policy.select_action(batch)
            ref.append(post(a).squeeze(0).cpu())

    # Splice path, same first observation, inference delay forced to zero.
    policy.reset()
    engine = _build("async", policy, pre, post, cfg, args, state_dim)
    with torch.inference_mode():
        batch = prepare_chunk_batch(policy, prep(obs))
        chunk = (
            policy.predict_action_chunk(batch, noise=noise)
            if noise is not None
            else policy.predict_action_chunk(batch)
        )
        got = [post(chunk[:, i]).squeeze(0).cpu() for i in range(chunk.shape[1])][: engine._t_a]

    n = min(len(ref), len(got))
    err = max((ref[i] - got[i]).abs().max().item() for i in range(n))
    scale = max(r.abs().max().item() for r in ref[:n])
    print(f"\nselftest: compared {n} actions, chunk_len={engine._chunk_len}, T_a={engine._t_a}")
    print(f"  max |splice - sync| = {err:.3e}   (action scale {scale:.2f})")
    ok = err <= 1e-4
    print(f"  {'PASS' if ok else 'FAIL'}: the splice path reproduces the sync engine's commands")
    if not ok:
        for i in range(n):
            d = (ref[i] - got[i]).abs().max().item()
            if d > 1e-4:
                print(f"    first divergence at action {i}: {d:.3e}")
                break
    return 0 if ok else 1


def _drive(engine, make_obs, fps: float, ticks: int, label: str) -> dict:
    """A paced control loop reproducing LeRobot's own pacing.

    The deadline is measured from each tick's own start, not from an absolute schedule, because
    CycleTimer.wait computes ``deadline = cycle_start + ticks_done * tick_interval`` and re-stamps
    cycle_start every tick at the default interpolation_multiplier of 1. An overrunning tick is
    never clawed back: a tick costs max(dt, work) and the loop simply falls behind.
    """
    dt = 1.0 / fps
    engine.start()
    t0 = time.perf_counter()
    starved = late = 0
    # Jump between consecutive commands, measured at the engine's output so sync and async are
    # directly comparable. This is what the arm actually feels, and it is the honest way to ask
    # whether splicing is jerkier than the engine it replaces -- chunked execution has a seam
    # either way, at the boundary between one chunk and the next.
    jumps, prev = [], None
    for _ in range(ticks):
        tick_start = time.perf_counter()
        action = engine.get_action(make_obs())
        if action is None:
            starved += 1
        else:
            if prev is not None:
                jumps.append((action - prev).abs().max().item())
            prev = action
        remaining = dt - (time.perf_counter() - tick_start)
        if remaining > 0:
            precise_sleep(remaining)
        else:
            late += 1
    elapsed = time.perf_counter() - t0
    engine.stop()
    jumps.sort()
    return {
        "label": label,
        "ticks": ticks,
        "elapsed_s": elapsed,
        "hz": ticks / elapsed,
        "starved": starved,
        "late": late,
        "jump_med": jumps[len(jumps) // 2] if jumps else 0.0,
        "jump_p99": jumps[int(len(jumps) * 0.99)] if jumps else 0.0,
        "jump_max": jumps[-1] if jumps else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("policy_path", help="e.g. ~/ckpt/loopwatt_peg_diffusion_k16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--ticks", type=int, default=300)
    p.add_argument("--execution-horizon", type=int, default=0, help="T_a; 0 = n_action_steps")
    p.add_argument("--safety-margin", type=int, default=2, help="spare ticks kept before re-planning")
    p.add_argument("--mode", default="both", choices=["both", "async", "sync"])
    p.add_argument("--selftest", action="store_true", help="correctness only, then exit")
    p.add_argument("--trt-engine-dir", default="")
    p.add_argument("--trt-precision", default="fp16")
    p.add_argument("--metrics", default="")
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    policy_path = str(Path(args.policy_path).expanduser())
    cfg, policy, pre, post = _load(policy_path, args.device)

    if args.trt_engine_dir:
        from runtime.trt_unet import attach_trt_unet

        attach_trt_unet(policy, Path(args.trt_engine_dir).expanduser(), args.trt_precision)
        print(f"[trt] U-Net -> {args.trt_engine_dir}/unet_{args.trt_precision}.plan")

    make_obs, state_dim, cams, (h, w) = _obs_maker(cfg)
    n_act = int(getattr(cfg, "n_action_steps", 1))
    horizon = getattr(cfg, "horizon", getattr(cfg, "chunk_size", None))
    print(
        f"\npolicy {cfg.type}  horizon/chunk={horizon}  n_action_steps={n_act}  "
        f"K={getattr(cfg, 'num_inference_steps', None)}  cams={len(cams)} at {h}x{w}  "
        f"device={args.device}"
    )

    if args.selftest:
        sys.exit(_selftest(cfg, policy, pre, post, args, state_dim))

    # Warm up CUDA kernels; the first inference is not representative.
    warm = _build("sync", policy, pre, post, cfg, args, state_dim)
    warm.start()
    for _ in range(3):
        warm.get_action(make_obs())
    warm.stop()
    policy.reset()
    pre.reset()
    post.reset()

    dt_ms = 1000.0 / args.fps
    rows, async_engine = [], None
    for kind in ("sync", "async") if args.mode == "both" else (args.mode,):
        engine = _build(kind, policy, pre, post, cfg, args, state_dim)
        if kind == "async":
            async_engine = engine
        rows.append(_drive(engine, make_obs, args.fps, args.ticks, kind))
        policy.reset()
        pre.reset()
        post.reset()

    print(f"\n{args.ticks} ticks at a nominal {args.fps:.0f} Hz ({dt_ms:.1f} ms/tick)\n")
    print(
        f"{'engine':<8}{'elapsed':>9}{'eff Hz':>9}{'late':>7}{'stalled':>9}"
        f"{'jump med':>10}{'p99':>8}{'max':>8}"
    )
    for r in rows:
        print(
            f"{r['label']:<8}{r['elapsed_s']:>8.2f}s{r['hz']:>9.2f}{r['late']:>7}{r['starved']:>9}"
            f"{r['jump_med']:>10.3f}{r['jump_p99']:>8.2f}{r['jump_max']:>8.2f}"
        )
    print("  jump = max joint change between consecutive commands, in action units")

    if async_engine is not None:
        s = async_engine.summary()
        print(
            f"\nasync detail: {s['inferences']} chunks, T_a={s['t_a']} of {s['chunk_len']} available, "
            f"L_med={s['L_med_ms']:.1f} ms (max {s['L_max_ms']:.1f}), d_med={s['d_med']:.0f}"
        )
        print(
            f"              stalls: {s['stall_startup']} filling the first chunk (one-off), "
            f"{s['stall_steady']} in steady state; slack floor {s['slack_ticks_min']}"
        )
        sync_lo, sync_hi = s["L_med_ms"], s["L_med_ms"] + (n_act - 1) * dt_ms
        print(
            f"              STALENESS  async {s['stale_min_ms']:.0f}/{s['stale_med_ms']:.0f}/"
            f"{s['stale_max_ms']:.0f} ms   sync would be {sync_lo:.0f}/"
            f"{(sync_lo + sync_hi) / 2:.0f}/{sync_hi:.0f} ms"
        )
        print(
            f"              splice seam: med {s['splice_jump_med']:.3f}, "
            f"max {s['splice_jump_max']:.3f} (action units, consecutive commands)"
        )
        ok = s["stall_steady"] == 0 and s["stale_max_ms"] <= s["stale_bound_ms"] * 1.25
        print(
            f"              {'OK' if ok else 'PROBLEM'}: staleness bound for T_a={s['t_a']} is "
            f"~{s['stale_bound_ms']:.0f} ms"
        )


if __name__ == "__main__":
    main()
