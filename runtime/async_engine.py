"""Asynchronous chunked inference for lerobot-rollout: run the policy off the control thread.

Why this exists. LeRobot ships two inference engines. `SyncInferenceEngine` runs the policy inline
("no background thread", sync.py:71), so a 346 ms inference blocks the 30 Hz control loop and the
arm holds its last command for 11 ticks. `RTCInferenceEngine` is asynchronous but gated behind
`policy.supports_rtc()`, which only the flow-matching VLAs implement -- Diffusion and ACT both
inherit `return False` from pretrained.py:278. So neither of our policies can overlap inference with
execution, and the measured cadence collapses accordingly:

    sync cycle  = T_a*dt + L   ->  K=8, T_a=16: 533 + 346 = 879 ms / 16 actions = 18.2 Hz
    async cycle = T_a*dt       ->  533 ms / 16 actions = 30.0 Hz, provided L <= T_a*dt

That first line is not a model fit after the fact; 18.2 Hz is what the rollout reported.

This engine gives us the second line without RTC. It is deliberately *not* RTC: RTC's guided mode
computes its prefix correction by autograd through the denoiser (modeling_rtc.py:159), which costs a
backward pass per denoising step and cannot run on a TensorRT engine. Plain overlap needs no
gradients, so it composes with runtime/trt_unet.py.

How it works. A worker thread owns the policy and calls `select_action` in a loop, pushing each
action into a buffer. The control thread only pops. Because the policy does its own chunking
internally -- one expensive `predict_action_chunk` then `n_action_steps - 1` cheap queue pops
(modeling_diffusion.py:154-160) -- the worker naturally produces actions in bursts, and the buffer
absorbs the burstiness. Nothing in the policy is modified, so this works for Diffusion and ACT
alike.

What it measures. `get_action` is allowed to return None, and the control loop responds by calling
`timer.note_starved_tick()` and sending nothing (strategies/core.py:418-423). So:

    stall = a tick where the buffer was empty   (starved; the arm holds)
    slack = the buffer depth when it was lowest (ticks of margin that were never needed)

Those are the two quantities the P1 proposal is about, and under the sync engine slack is
structurally unmeasurable because it is always zero.

Standalone test, no robot and no cameras -- drives both engines through a paced loop and compares:

    python runtime/async_engine.py ~/ckpt/loopwatt_peg_diffusion_k16 --fps 30 --ticks 300
"""

import argparse
import csv
import logging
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

from lerobot.policies.utils import prepare_observation_for_inference  # noqa: E402
from lerobot.utils.robot_utils import precise_sleep  # noqa: E402

# LeRobot moved the inference engines between the version pinned in ~/lw310 on the Jetson (top-level
# `lerobot.inference`) and the newer checkout this was developed against (`lerobot.rollout.
# inference`). The contract is identical in both -- the same five abstract members, the same
# SyncInferenceEngine signature, and the same create_inference_engine call site -- so support both
# layouts rather than pinning the repo to one. The older layout also routes get_action through
# inference/dispatch.py, whose extra hooks (dispatch_allowed, acknowledge_hold, record_dispatch)
# all have permissive defaults on the base class, so nothing here has to implement them.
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

# No `from __future__ import annotations` in this file on purpose: draccus resolves the dataclass
# field annotations below at runtime, and deferring them is the same trap that broke the py3.10
# rollout fixes (see jetson/py310_fix.py). PEP 604 unions work natively on 3.10 anyway.


@InferenceEngineConfig.register_subclass("asyncchunk")
@dataclass
class AsyncChunkInferenceConfig(InferenceEngineConfig):
    """Overlap chunked inference with execution. Select with ``--inference.type=asyncchunk``."""

    # How many actions to keep buffered ahead of the control loop. 0 means n_action_steps, which
    # gives the loop a full chunk of cover and makes the feasibility test exactly L <= T_a*dt.
    prefetch: int = 0
    # Where to write the per-call trace. Empty means no CSV.
    metrics_path: str = ""


class AsyncChunkInferenceEngine(InferenceEngine):
    """Chunked inference on a background thread; the control thread never blocks on the policy."""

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
        prefetch: int = 0,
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
        self._prefetch = int(prefetch) or int(getattr(policy.config, "n_action_steps", 1) or 1)
        self._metrics_path = metrics_path

        self._buf: deque = deque()
        self._lock = threading.Lock()
        self._obs_lock = threading.Lock()
        self._policy_lock = threading.Lock()
        self._latest_obs = None
        # Set whenever the worker might have something to do: new observation, or room in the
        # buffer. The worker clears it before waiting so a signal during work is not lost.
        self._wake = threading.Event()
        self._shutdown = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed = False

        self._t0 = time.perf_counter()
        self._calls: list[tuple] = []  # (t_rel_s, dur_ms, depth_before, depth_after)
        self._pops = 0
        self._starved = 0
        # The buffer starts empty, so the first chunk always starves the loop for L. That is a real
        # one-time cost but it is not the steady-state behaviour the feasibility test is about, so
        # it is counted separately rather than folded into the stall rate.
        self._starved_startup = 0
        self._has_popped = False
        self._min_depth: int | None = None
        self._staleness: list = []

        logger.info(
            "AsyncChunkInferenceEngine initialized (device=%s, prefetch=%d, fps=%.1f)",
            self._device,
            self._prefetch,
            self._fps,
        )

    # ------------------------------------------------------------------
    # InferenceEngine contract
    # ------------------------------------------------------------------

    @property
    def control_thread_owns_policy(self) -> bool:
        """False: the worker thread owns the policy, so queries must be served there."""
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
        logger.info("AsyncChunkInferenceEngine started (worker thread, prefetch=%d)", self._prefetch)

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
        """Clear episode state. Takes the policy lock so the worker is not mid-inference."""
        logger.info("Resetting async inference state (policy + processors + buffer)")
        with self._policy_lock:
            with self._lock:
                self._buf.clear()
            with self._obs_lock:
                self._latest_obs = None
            self._policy.reset()
            self._preprocessor.reset()
            self._postprocessor.reset()
            self._discard_task_change()
        self._wake.set()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        self._wake.set()

    # notify_observation is deliberately NOT overridden. The control loop calls it with
    # `obs_processed` (strategies/core.py:218), which is the output of
    # robot_observation_processor -- a different shape from the `build_dataset_frame` output that
    # get_action receives, and it is published first on the same tick. Storing both in one slot
    # would let the worker consume the wrong format. RTC keeps the two apart and rebuilds the
    # frame itself; we simply take observations from get_action, which is called on every tick
    # that needs an action. That is every tick at the default interpolation_multiplier of 1 --
    # raising the multiplier would let observations go stale by up to that many ticks.

    def get_action(self, obs_frame: dict | None):
        """Pop one buffered action. Returns None when the buffer is empty -- a stalled tick.

        This never touches the policy, so it costs microseconds whatever K is. That is the whole
        point: under the sync engine this call *is* the inference.
        """
        if obs_frame is not None:
            self._publish_obs(obs_frame)

        with self._lock:
            if self._buf:
                action, task, obs_t = self._buf.popleft()
                # Age of the observation this action was computed from, at the moment it is sent.
                # Cadence and stalls say nothing about this, and it is what actually destabilises
                # the arm: a command derived from where the robot was half a second ago.
                self._staleness.append((time.perf_counter() - obs_t) * 1e3)
                self._pops += 1
                self._has_popped = True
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
        # Label the action with the task that was in force when it was computed, not now: a task
        # change landing mid-flight must not relabel actions already in the buffer.
        self._set_dispatched_task(task)
        return action

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    def _publish_obs(self, obs_frame: dict) -> None:
        with self._obs_lock:
            self._latest_obs = copy(obs_frame)
        self._wake.set()

    def _run(self) -> None:
        chunk_obs_t = None
        while not self._shutdown.is_set():
            if self._paused.is_set():
                self._wait()
                continue

            with self._lock:
                depth = len(self._buf)
            if depth >= self._prefetch:
                self._wait()
                continue

            with self._obs_lock:
                obs = self._latest_obs
            if obs is None:
                self._wait()
                continue

            t_start = time.perf_counter()
            try:
                action, task = self._infer(obs)
            except Exception:
                # A dead worker must be visible to the controller rather than silently starving it.
                logger.exception("async inference worker failed; engine marked failed")
                self._failed = True
                return
            dur_ms = (time.perf_counter() - t_start) * 1e3

            # A slow call ran a real inference, so it starts a new chunk whose observation is the
            # one read at t_start. A fast call only popped that chunk's internal queue, so its
            # action still belongs to the earlier observation.
            if dur_ms > 2.5 * (1000.0 / self._fps) or chunk_obs_t is None:
                chunk_obs_t = t_start

            with self._lock:
                before = len(self._buf)
                self._buf.append((action, task, chunk_obs_t))
                self._calls.append((t_start - self._t0, dur_ms, before, len(self._buf)))

    def _wait(self) -> None:
        self._wake.clear()
        self._wake.wait(timeout=0.02)

    def _infer(self, obs_frame: dict):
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
                with self._lock:
                    self._buf.clear()
            observation = prepare_observation_for_inference(observation, self._device, task, self._robot_type)
            observation = self._preprocessor(observation)
            action = self._policy.select_action(observation)
            action = self._postprocessor(action)
        return action.squeeze(0).cpu(), task

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Stall and slack, plus the inference latency that drives both."""
        dt_ms = 1000.0 / self._fps
        # A worker call is a real inference when it costs far more than a control tick; the cheap
        # ones are the policy popping its own internal chunk queue.
        slow = [d for _, d, _, _ in self._calls if d > 2.5 * dt_ms]
        ticks = self._pops + self._starved
        steady_ticks = ticks - self._starved_startup
        steady_stall = self._starved - self._starved_startup
        return {
            "ticks": ticks,
            "stall_ticks": self._starved,
            "stall_startup": self._starved_startup,
            "stall_steady": steady_stall,
            "stall_pct": (100.0 * steady_stall / steady_ticks) if steady_ticks else 0.0,
            "slack_ticks_min": self._min_depth if self._min_depth is not None else 0,
            "prefetch": self._prefetch,
            "inferences": len(slow),
            "L_med_ms": statistics.median(slow) if slow else 0.0,
            "L_max_ms": max(slow) if slow else 0.0,
            "d_steps": int(-(-statistics.median(slow) // dt_ms)) if slow else 0,
            "stale_med_ms": statistics.median(self._staleness) if self._staleness else 0.0,
            "stale_max_ms": max(self._staleness) if self._staleness else 0.0,
            "stale_min_ms": min(self._staleness) if self._staleness else 0.0,
        }

    def _write_metrics(self) -> None:
        if not self._metrics_path:
            return
        path = Path(self._metrics_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "dur_ms", "depth_before", "depth_after"])
            w.writerows([(f"{t:.4f}", f"{d:.3f}", a, b) for t, d, a, b in self._calls])
        logger.info("async inference trace -> %s (%d calls)", path, len(self._calls))


def install() -> None:
    """Teach lerobot-rollout how to build this engine. Idempotent.

    `create_inference_engine` dispatches on isinstance and raises on anything it does not know
    (factory.py:127), so registering the config with draccus is necessary but not sufficient. The
    RTC gate at context.py:348 is also an isinstance test against RTCInferenceConfig, so our config
    sails past `supports_rtc()` without needing the policy to implement it.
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
            prefetch=config.prefetch,
            metrics_path=config.metrics_path,
        )

    context.create_inference_engine = create_inference_engine
    context._asyncchunk_installed = True


# ----------------------------------------------------------------------
# Standalone test: no robot, no cameras
# ----------------------------------------------------------------------


def _load(policy_path: str, device: str):
    """Load a checkpoint the way the trials do, including the saved processor pipelines."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg)
    policy.eval()
    # The pipelines were saved with device_processor.device="cuda"; loading them anywhere else
    # fails until that is overridden. LeRobot moves the policy automatically but not the processors.
    override = {"device_processor": {"device": device}}
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=policy_path, preprocessor_overrides=override, postprocessor_overrides=override
    )
    return cfg, policy, pre, post


def _obs_maker(cfg):
    import numpy as np

    feats = cfg.input_features
    state_key = next(k for k in feats if k.endswith("state"))
    state_dim = feats[state_key].shape[0]
    cams = [k for k in feats if "image" in k]
    h, w = feats[cams[0]].shape[1:]

    def make():
        obs = {state_key: np.zeros(state_dim, dtype=np.float32)}
        for c in cams:
            obs[c] = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        return obs

    return make, state_dim, cams, (h, w)


def _drive(engine, make_obs, fps: float, ticks: int, label: str) -> dict:
    """A paced control loop. Sync blocks here and runs late; async pops and stays on cadence.

    The deadline is measured from each tick's own start, not from an absolute schedule, because
    that is what LeRobot does: CycleTimer.wait computes
    ``deadline = cycle_start + ticks_done * tick_interval`` and, at the default
    interpolation_multiplier of 1, cycle_start is re-stamped every tick (cycle_timer.py:379).
    So an overrunning tick is never clawed back on the next one -- a tick costs max(dt, work) and
    the loop simply falls behind. Letting the loop catch up would hide the entire sync penalty.
    """
    dt = 1.0 / fps
    engine.start()
    t0 = time.perf_counter()
    starved = late = 0
    for _ in range(ticks):
        tick_start = time.perf_counter()
        if engine.get_action(make_obs()) is None:
            starved += 1
        remaining = dt - (time.perf_counter() - tick_start)
        if remaining > 0:
            # precise_sleep, not time.sleep: this is what the real loop calls, and plain sleep
            # overshoots by several ms per tick on macOS, which shows up as a phantom cadence loss.
            precise_sleep(remaining)
        else:
            late += 1
    elapsed = time.perf_counter() - t0
    engine.stop()
    return {
        "label": label,
        "ticks": ticks,
        "elapsed_s": elapsed,
        "hz": ticks / elapsed,
        "starved": starved,
        "late": late,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("policy_path", help="e.g. ~/ckpt/loopwatt_peg_diffusion_k16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--ticks", type=int, default=300)
    p.add_argument("--prefetch", type=int, default=0, help="0 = n_action_steps")
    p.add_argument("--mode", default="both", choices=["both", "async", "sync"])
    p.add_argument("--trt-engine-dir", default="", help="also swap the DP U-Net to TensorRT")
    p.add_argument("--trt-precision", default="fp16")
    p.add_argument("--metrics", default="", help="write the async per-call trace here")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    policy_path = str(Path(args.policy_path).expanduser())
    cfg, policy, pre, post = _load(policy_path, args.device)

    if args.trt_engine_dir:
        from runtime.trt_unet import attach_trt_unet

        attach_trt_unet(policy, Path(args.trt_engine_dir).expanduser(), args.trt_precision)
        print(f"[trt] U-Net -> {args.trt_engine_dir}/unet_{args.trt_precision}.plan")

    make_obs, state_dim, cams, (h, w) = _obs_maker(cfg)
    n_act = getattr(cfg, "n_action_steps", 1)
    horizon = getattr(cfg, "horizon", getattr(cfg, "chunk_size", None))
    print(
        f"\npolicy {cfg.type}  horizon/chunk={horizon}  n_action_steps={n_act}  "
        f"K={getattr(cfg, 'num_inference_steps', None)}  state={state_dim}  "
        f"cams={len(cams)} at {h}x{w}  device={args.device}"
    )

    def build(kind):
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
            **common, fps=args.fps, prefetch=args.prefetch, metrics_path=args.metrics
        )

    warm = build("sync")
    warm.start()
    for _ in range(3):
        warm.get_action(make_obs())
    warm.stop()
    policy.reset()
    pre.reset()
    post.reset()

    rows, async_engine = [], None
    for kind in ("sync", "async") if args.mode == "both" else (args.mode,):
        engine = build(kind)
        if kind == "async":
            async_engine = engine
        rows.append(_drive(engine, make_obs, args.fps, args.ticks, kind))
        policy.reset()
        pre.reset()
        post.reset()

    dt_ms = 1000.0 / args.fps
    print(f"\n{args.ticks} ticks at a nominal {args.fps:.0f} Hz ({dt_ms:.1f} ms/tick)\n")
    print(f"{'engine':<8}{'elapsed':>9}{'eff Hz':>9}{'late':>7}{'stalled':>9}{'stall %':>9}")
    for r in rows:
        print(
            f"{r['label']:<8}{r['elapsed_s']:>8.2f}s{r['hz']:>9.2f}{r['late']:>7}"
            f"{r['starved']:>9}{100.0 * r['starved'] / r['ticks']:>8.1f}%"
        )

    if async_engine is not None:
        s = async_engine.summary()
        print(
            f"\nasync detail: {s['inferences']} inferences, L_med={s['L_med_ms']:.1f} ms "
            f"(max {s['L_max_ms']:.1f}), d={s['d_steps']} ticks"
        )
        print(f"              prefetch={s['prefetch']} ticks, slack floor={s['slack_ticks_min']} ticks")
        sync_min, sync_max = s["L_med_ms"], s["L_med_ms"] + (n_act - 1) * dt_ms
        print(
            f"              ACTION STALENESS  async {s['stale_min_ms']:.0f}/"
            f"{s['stale_med_ms']:.0f}/{s['stale_max_ms']:.0f} ms (min/med/max)   "
            f"sync would be {sync_min:.0f}/{(sync_min + sync_max) / 2:.0f}/{sync_max:.0f} ms"
        )
        print(
            f"              stalls: {s['stall_startup']} filling the first chunk (one-off), "
            f"{s['stall_steady']} in steady state"
        )
        budget = s["prefetch"] * dt_ms
        verdict = "FEASIBLE" if s["L_med_ms"] <= budget and s["stall_steady"] == 0 else "INFEASIBLE"
        print(f"              L_med {s['L_med_ms']:.1f} ms vs budget {budget:.1f} ms -> {verdict}")


if __name__ == "__main__":
    main()
