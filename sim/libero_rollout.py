r"""Closed-loop LIBERO rollouts with K and T_a exposed as knobs.

This is the quality half of the two-stage join (docs/libero_plan.md). It replaces the
teacher-forced offline proxies e_gt / e_joint, which were flat in K, with online success.

  K    = policy.config.num_steps       flow-matching integration steps (analog of DDIM steps)
  T_a  = policy.config.n_action_steps  actions executed per inference (chunk_size caps it at 50)

Both are inference-time settings, so one checkpoint covers the whole grid.

ENVIRONMENT: this wraps lerobot's own `LiberoEnv` rather than driving OffScreenRenderEnv directly.
That is deliberate and was learned the hard way. A hand-rolled observation path diverged from the
reference in four places at once -- a vertical flip where LIBERO needs a 180-degree rotation, a
zeros(7) settle action where the reference opens the gripper with [0,...,0,-1], no explicit
`use_delta`, and the wrong episode cap -- and the only symptom was a success rate of 20% against a
reference of 100% on the same task. None of them raised an error. Preprocessing that a reference
implementation already owns should not be reimplemented.

Per episode it writes one row; per inference it accumulates latency, so the same run yields the
L(K) curve on whatever device it ran on. Power is NOT measured here -- it comes from the Jetson
grid in results/chunk_bench.csv. Parallel rollouts cannot measure power at all, because batching
changes per-inference energy.

  LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py --k 1 --ta 10 --episodes 10
"""

import argparse
import collections
import contextlib
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

# Half precision runs through AUTOCAST rather than a weight cast. lerobot's shared
# flow-matching code (`policies/common/flow_matching.py`) builds fp32 tensors internally --
# noise, time steps, interpolants -- whatever dtype the model is in, so casting the weights
# alone raises "mat1 and mat2 must have the same dtype" inside `denoise_step`, and patching
# each one is whack-a-mole in code we do not own. Autocast fixes it at every matmul, and it is
# also the faithful target: tensor cores take fp16 inputs and accumulate in fp32, which is what
# autocast does. Scoped to the policy call so a half-precision action never reaches the env.
AUTOCAST = contextlib.nullcontext()

from lerobot.sim.integrations.libero import (
    LiberoEnv,
    TASK_SUITE_MAX_STEPS,
    _get_suite,
    canonical_observation,
)
from servo_power import ActuatorEnergy, DEFAULT_SPEC, joint_indexes, read_tau_qvel

REPO = "HuggingFaceVLA/smolvla_libero"
RES = 256   # the checkpoint's declared input size

FIELDS = ["run_id", "device", "suite", "task_id", "episode", "init_state", "seed", "k", "ta",
          "res", "cameras", "vlm_layers", "dtype", "compress", "rtc", "rtc_sched", "rtc_weight",
          "phase_hi", "phase_ta_hi", "ta_lo", "ta_hi", "dose", "d_lo", "d_hi", "phase_steps", "chunk_d", "e_act_by_phase",
          "async_mode", "delay_ms", "d", "mean_staleness",
          "success", "steps", "n_infer", "stall_steps", "lat_med_ms", "lat_p99_ms",
          "e_mech_j", "e_brake_j", "s_tau2", "t_active_s", "e_actuator_j", "servo_spec",
          "wall_s", "task"]


def check_out_header(out: Path, fields: list[str]) -> None:
    """Refuse to append rows whose columns do not match the file already on disk.

    Same guard as bench/chunk_bench.py. A schema change that silently appends mismatched rows is
    worse than a crash: the file still parses and every later analysis is quietly wrong.
    """
    if not out.exists() or out.stat().st_size == 0:
        return
    with out.open() as f:
        have = (f.readline().strip() or "").split(",")
    if have != fields:
        raise SystemExit(
            f"{out} has columns {have}\nbut this run writes {fields}\n"
            f"Write to a new --out, or move the old file aside.")


def seed_everything(seed: int) -> None:
    """Seed every source of randomness in a rollout.

    This matters more than it looks. The policy is stochastic -- flow matching draws fresh noise
    per chunk -- so the same (init_state, K) can succeed in one run and fail in the next. Pairing
    on init state removes scene variance but NOT sampling variance, so an unseeded single episode
    per cell is a coin flip rather than a measurement, and a McNemar test over such cells reads
    noise as a K effect.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def truncate_vlm(policy, n):
    r"""Keep only the first n layers of the VLM and the action expert. The depth knob.

    This is early exit without the training. DeeR-VLA (arXiv 2411.02359) gets 5.2-6.5x off the
    LLM by attaching exits to intermediate layers and solving thresholds from a compute budget --
    but that needs a multi-exit training run. The crude version is free: `SmolVLMWithExpertModel`
    already truncates by plain list slicing when `num_vlm_layers` is set, and `get_model_layers`
    recomputes the VLM-to-expert pairing from the two counts on every forward. So truncating
    **both** stacks to n keeps `multiple_of = n // n = 1`, which is the pairing the checkpoint was
    trained with -- layer i of the VLM against layer i of the expert -- just stopped early.

    Truncating only the VLM would give `multiple_of = 0` and silently re-index the expert layers,
    which is why both are cut together.

    Unlike every other knob here this one scales BOTH halves of the cost: the prefix and the
    per-step expert. It is also the one most likely to fail outright, because `action_out_proj`
    was trained on the features of the last layer and now reads layer n-1 instead. That is the
    experiment: does the policy degrade gracefully with depth, or fall off a cliff?
    """
    vwe = policy.model.vlm_with_expert
    text = vwe.get_vlm_model().text_model
    have = len(text.layers)
    if not 0 < n <= have:
        raise SystemExit(f"--vlm-layers must be in 1..{have}, got {n}")
    text.layers = text.layers[:n]
    vwe.lm_expert.layers = vwe.lm_expert.layers[:n]
    vwe.num_vlm_layers = n
    vwe.num_expert_layers = n
    return have


def load_policy(k, ta, device, res=None, rtc=None, rtc_weight=10.0, rtc_sched=None,
                vlm_layers=None, dtype=None, sparsity=None, wbits=0, rank=0,
                svd_seed=0):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(REPO)
    policy.config.num_steps = k
    policy.config.n_action_steps = ta
    if res:
        # The resolution knob. SmolVLM2's prefix is dominated by vision tokens, which scale with
        # this, so it is the only knob on the 288 ms prefix that needs no retraining. The
        # checkpoint's own value is 512; anything else is out of distribution by construction.
        policy.config.resize_imgs_with_padding = (res, res)
    if rtc:
        from lerobot.configs.types import RTCAttentionSchedule
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        # mode="guided" is the inference-time Jacobian guidance, which needs no RTC-trained
        # checkpoint; mode="trained" would. execution_horizon is set per episode to T_a.
        # The schedule decides how the guidance weight falls off past the d committed actions:
        # ZEROS holds only those and guides nothing else, ONES holds everything to the horizon,
        # LINEAR and EXP decay between. That is how hard continuity is enforced.
        kw = {} if rtc_sched is None else {
            "prefix_attention_schedule": RTCAttentionSchedule(rtc_sched.upper())}
        policy.config.rtc_config = RTCConfig(enabled=True, mode=rtc, execution_horizon=ta,
                                             max_guidance_weight=rtc_weight, **kw)
        policy.init_rtc_processor()
    if vlm_layers:
        had = truncate_vlm(policy, vlm_layers)
        print(f"VLM depth: {had} -> {vlm_layers} layers (VLM and expert both)")
    if sparsity or wbits or rank:
        # Weight-space knobs, applied before .to(device) so the prune/round happens once on CPU
        # fp32 weights. These are ACCURACY knobs only in this harness -- see sim/compress.py on
        # why unstructured sparsity and fake quantization buy no energy on the hardware we have.
        import compress
        compress.apply(policy.model, sparsity=sparsity, wbits=wbits, rank=rank,
                       seed=svd_seed)
    if dtype:
        # fp16 is a LATENCY knob, and after the n=50 boundary sweep latency is the dominant term in
        # E_succ: the AGX prefix is 185.7 ms fp32 against 48.2 ms fp16, which is d=4 -> d=1. The
        # only open question is whether the numerics cost accuracy, and that is answerable in sim
        # for free -- but NOT on MPS. Metal's matmul asserts at the driver level on a mixed-dtype
        # accumulate ("Destination NDArray and Accumulator NDArray cannot have different
        # datatype"), which aborts the process rather than raising, so there is nothing to catch
        # and no partial result. Refuse up front instead. Run half precision on the AGX's CUDA
        # torch, or screen it with frozen-observation deviation on CPU (`knob_screen.py`).
        if device == "mps":
            raise SystemExit(
                f"--dtype {dtype} cannot run on MPS: Metal aborts the process on mixed-dtype "
                f"matmul. Use --device cpu, or run it on CUDA.")
        global AUTOCAST
        # The shipped checkpoint is already mixed -- VLM in bf16, projections in fp32 -- and CPU
        # `layer_norm` refuses fp16 activations against bf16 parameters ("mixed dtype (CPU)").
        # Normalising the base to fp32 gives autocast one consistent master copy, so what this
        # measures is fp16 MATMUL numerics with everything else at full precision. That is the
        # dominant risk (fp16's narrow exponent range overflowing in attention), but it is NOT
        # identical to a checkpoint loaded wholly in fp16, which is what `bench/smolvlm_prefix_bench.py`
        # timed on the AGX. Read a pass here as "fp16 arithmetic is safe", not "an fp16 checkpoint is safe".
        policy.to(dtype=torch.float32)
        AUTOCAST = torch.autocast(device, dtype=getattr(torch, dtype))
    policy.to(device).eval()
    # The shipped preprocessor pins device="cuda"; without the override every batch lands on a
    # device the policy is not on.
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=REPO,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    if dtype:
        # The image path casts itself at the patch embedding, but `state_proj` does not, so a fp32
        # state against fp16 weights raises "mat1 and mat2 must have the same dtype". Cast every
        # float in the batch rather than that one key: the normalisation stats are fp32 too, and
        # which tensors reach a Linear first is an implementation detail of the policy.
        want = getattr(torch, dtype)

        def pre(batch, _p=pre, _d=want):
            return {k: (v.to(_d) if torch.is_tensor(v) and v.is_floating_point() else v)
                    for k, v in _p(batch).items()}
    return policy, pre, post


def to_batch(obs, task_text):
    """LiberoEnv returns {"pixels": {...}, "robot_state": {...}}; canonical_observation is the
    reference mapping to LeRobot keys -- it rotates images 180 degrees and builds the 8-D state.
    Calling it rather than reimplementing it is the whole point of wrapping LiberoEnv."""
    canon = canonical_observation(obs)
    out = {"task": task_text}
    for k, v in canon.items():
        if k.startswith("observation.image"):
            out[k] = torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1).float() / 255.0
        elif k == "observation.state":
            out[k] = torch.from_numpy(np.asarray(v, dtype=np.float32))
    if not any(k.startswith("observation.") for k in out):
        raise SystemExit(f"no observation keys after canonicalisation; got {sorted(canon)}")
    return out


CAMS = {"both": (), "agentview": ("observation.images.image2",),
        "wrist": ("observation.images.image",)}


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


class QueuedPolicy:
    """The policy's own action queue: observe, infer a chunk, execute T_a of it, repeat.

    This is what every published eval does and what `select_action` implements internally. The
    cameras are dropped AFTER the preprocessor, not before: the normalizer is built from the
    checkpoint's declared input features and wants every one of them, while `prepare_images`
    keeps whatever keys survive and (with empty_cameras=0) does not pad for the missing ones. So
    dropping late is what actually removes the camera's vision tokens from the prefix.
    """

    def __init__(self, policy, pre, post, ta, drop=()):
        self.policy, self.pre, self.post, self.ta, self.drop = policy, pre, post, ta, drop

    def reset(self):
        self.policy.reset()

    def warmup_hold(self):
        """Control steps the arm must hold before its first chunk is available. Zero here: the
        policy's queue is filled by the first `select_action`, which is what a synchronous eval
        does."""
        return 0

    def will_infer(self):
        """Whether the next `act` launches a chunk. The delay in force only matters at a launch --
        on a warm step the observation is ignored entirely -- so this is the only moment a
        per-phase delay needs to be decided, and the only moment a dose should be counted."""
        return self.policy.count_queued_actions() == 0

    def act(self, batch, d=None, ta=None):
        """Returns (action, did_infer, index within the executed chunk).

        `d` is accepted and ignored: this actor executes from chunk index 0 regardless of the
        delay, which is precisely the naive time base. Only RtcPolicy indexes by `d`.

        `ta` exists only to match RtcPolicy's signature -- the loop calls one `act` for both. It
        is NOT implementable here: this path executes from lerobot's own internal action queue,
        whose length is `policy.config.n_action_steps`, fixed when the policy was built. Changing
        it mid-episode would desynchronise `idx` below from the real queue depth and silently
        mis-attribute which chunk each action came from. So a per-phase horizon is refused rather
        than ignored. (Regression guard: this argument was added to RtcPolicy for the phase-horizon
        sweep and not here, which broke `--rtc off` with a TypeError for every run after it -- an
        arity mismatch that no sweep exercised because every sweep used `--rtc guided`.)"""
        if ta is not None and int(ta) != self.ta:
            raise SystemExit(
                f"--rtc off cannot change the chunk horizon mid-episode (asked {ta}, built with "
                f"{self.ta}). A per-phase T_a needs the RTC path, which slices its own prefix; "
                f"re-run with --rtc guided or drop --phase-ta-hi.")
        fresh = self.policy.count_queued_actions() == 0
        b = {k: v for k, v in self.pre(batch).items() if k not in self.drop}
        with torch.inference_mode(), AUTOCAST:
            action = self.post(self.policy.select_action(b))
        idx = 0 if fresh else self.ta - self.policy.count_queued_actions() - 1
        return action, fresh, idx


class RtcPolicy(QueuedPolicy):
    r"""Real-time chunking: the same pipeline, but each chunk is conditioned on the one it replaces.

    WHY THIS IS THE KNOB THAT MATTERS. Staleness is not a nuisance here, it is the binding
    constraint: success goes 7/10 at d=0 to 0/10 at d>=5 (results/staleness.csv), and measured
    latency puts the real operating point at d=7. Plain chunking has no mechanism for this -- each
    chunk is drawn independently, so the arm jumps whenever a new chunk disagrees with the one it
    is already executing. RTC makes the new chunk an inpainting problem: the actions already
    committed during inference are held fixed and the rest is guided toward continuity with them.
    It buys delay tolerance with compute, which is the direction K refused to go.

    `select_action` asserts RTC is off, so the chunk schedule has to be ours. The alignment is the
    whole of it, and it is easy to get wrong:

      - Chunk index 0 is the step at which inference was LAUNCHED, not the step it is used at.
        Inference takes d steps, so indices 0..d-1 are executed from the PREVIOUS chunk while
        this one is still being computed. Those are what `inference_delay=d` holds fixed.
      - We therefore execute indices d .. d+T_a-1 of each chunk, which needs d + T_a <= chunk_size.
      - The next chunk is launched T_a steps later, so its index 0 is this chunk's index T_a:
        `prev_chunk_left_over = prev[:, T_a:]`.

    Guided RTC differentiates through the denoiser, so this path uses `no_grad` and NOT
    `inference_mode` -- an inference-mode tensor cannot be made to require grad, and the
    `enable_grad` inside RTCProcessor cannot escape it.
    """

    def __init__(self, policy, pre, post, ta, d, drop=()):
        super().__init__(policy, pre, post, ta, drop)
        self.d = d
        if d + ta > int(policy.config.chunk_size):
            raise SystemExit(f"RTC needs d + T_a <= chunk_size: {d} + {ta} > "
                             f"{policy.config.chunk_size}")
        self.reset()

    def reset(self):
        self.policy.reset()
        self.prev = None          # previous chunk, model space, index 0 = its launch step
        self.queue = []

    def will_infer(self):
        return not self.queue

    def warmup_hold(self):
        """`d` steps, because at t=0 no chunk exists yet.

        The first chunk is launched from obs(0) and lands `d` steps later, so the arm has nothing
        to execute until then and must hold. Without this the harness executes chunk index `d` at
        step 1, which silently skips the first `d` steps of planned motion -- a head start worth
        ~9% of a successful episode, and a confound in the aligned curve's own favour. Holding is
        also what a real arm does at startup."""
        return self.d

    def act(self, batch, d=None, ta=None):
        """`d` and `ta` may vary between chunks: the values in force when a chunk is LAUNCHED set
        its offset and its horizon, so a per-phase setting changes the chunks launched in that
        phase and nothing else. Chunks already in flight keep what they were computed with."""
        fresh = not self.queue
        if fresh:
            d = self.d if d is None else int(d)
            # The RTC prefix is "the actions of the previous chunk we did NOT execute", so it has
            # to be sliced with the horizon THAT chunk ran at. Slicing with a new, larger horizon
            # would silently drop actions that were never executed and hand RTC a prefix that does
            # not correspond to anything -- so this must happen before self.ta is updated.
            prefix = None if self.prev is None else self.prev[:, self.ta:]
            if ta is not None:
                self.ta = int(ta)
            if d + self.ta > int(self.policy.config.chunk_size):
                raise SystemExit(f"RTC needs d + T_a <= chunk_size: {d} + {self.ta} > "
                                 f"{self.policy.config.chunk_size}")
            self.d_last = d
            b = {k: v for k, v in self.pre(batch).items() if k not in self.drop}
            with torch.no_grad(), AUTOCAST:
                chunk = self.policy.predict_action_chunk(
                    b, inference_delay=d, prev_chunk_left_over=prefix,
                    execution_horizon=self.ta)
            # The postprocessor is documented upstream as free to modify its argument in place,
            # and `prev` has to survive in model space to be next chunk's RTC prefix, so the
            # queue gets clones rather than views into it.
            self.prev = chunk.detach()
            window = self.prev[:, d:d + self.ta].transpose(0, 1)
            self.queue = [row.clone() for row in window]
        idx = self.ta - len(self.queue)
        return self.post(self.queue.pop(0)), fresh, idx


def frame_of(obs):
    """What the policy sees, upright: both cameras side by side, rotated 180 like LIBERO needs.

    Taken from the observation already in hand rather than from env.render(), so the video shows
    the exact pixels the policy was given instead of a second, separately-rendered view. If the
    frames look wrong here, the policy got wrong frames.
    """
    pics = obs.get("pixels", {})
    tiles = [np.ascontiguousarray(pics[k][::-1, ::-1]) for k in sorted(pics)]
    return np.concatenate(tiles, axis=1) if tiles else None


def stale_obs(buf, d):
    """The observation `d` control steps old, or the oldest we have while the line fills."""
    return buf[-(d + 1)] if len(buf) > d else buf[0]


def phase_now(env, labeler):
    """Current task phase from ground-truth sim state.

    `_get_observations()` with its default `force_update=False` reads robosuite's cached
    observables rather than re-rendering, so this costs a dict build and not a render pass. The
    raw observation is not kept by LiberoEnv.step, which is why it is re-read here."""
    return labeler(env._get_observations())


def run_episode(env, actor, task_text, max_steps, device, dt, d,
                frames=None, seed=None, delay_for=None, d_max=None, ta_for=None):
    """One episode under the asynchronous splice model.

    ASYNC EXECUTION, STATED EXACTLY. On the real arm the policy computes chunk n+1 while the arm
    is still executing chunk n. Inference takes d = ceil(L/dt) control steps, so by the time a
    chunk is ready, the observation it was computed from is d steps old. Every action in that
    chunk is therefore at least d steps stale, and action i of the chunk is (d + i) steps stale
    when it executes.

    That is the whole of it: **async execution is computing the chunk from a d-step-old
    observation.** Simulating it does not need threads -- it needs a delay line. We keep a ring
    buffer of the last d+1 observations and always hand the policy the oldest one. On steps where
    the action queue is warm the observation is ignored anyway, so feeding the stale one
    unconditionally is exactly right and costs nothing.

    STALLS. Inference for chunk n+1 must start d steps before chunk n runs out, i.e. at
    T_a - d steps into the chunk. If d > T_a that moment is before the chunk began, the pipeline
    cannot keep up, and the arm holds its last pose for (d - T_a) steps per chunk. Holding burns
    actuator energy and makes no progress -- see sim/servo_power.py.

    d=0 reproduces the synchronous loop every published eval uses, which is the baseline this is
    measured against.
    """
    actor.reset()
    if seed is not None:
        seed_everything(seed)
    obs, _ = env.reset(seed=seed)
    inner_idx = joint_indexes(env._env)
    acc = ActuatorEnergy(dt)

    # Delay line, long enough for the largest delay any phase will ask for. Indexed from the
    # NEWEST end, because with a per-phase delay the depth we read at changes step to step.
    obs_buf = collections.deque([obs], maxlen=max(1, (d_max if d_max is not None else d) + 1))
    phase_steps = collections.Counter()
    chunk_d = collections.Counter()
    # Phases are labelled on EVERY run now, because per-phase actuator energy wants them even
    # when the delay is uniform. A task whose scene has no container-like target cannot be
    # labelled; that degrades to unlabelled energy rather than failing the rollout.
    labeler, raw_env, ph = None, None, ""
    try:
        from phases import PhaseLabeler, inner, keys_for
        raw_env = inner(env._env)
        labeler = PhaseLabeler(*keys_for(raw_env))
    except SystemExit as e:
        if delay_for is not None:
            raise
        print(f"       phases unavailable ({e}); energy will not be split by phase")
    d_now = d if delay_for is None else delay_for("reach")
    d_chunk = d_now
    stall_per_chunk = max(0, d_now - actor.ta)

    lat, success, steps, stalls, stale_sum, n_act = [], False, 0, 0, 0, 0
    last_gripper = -1.0

    # Hold until the first chunk exists. `get_libero_dummy_action()`'s [0,...,0,-1] is the
    # reference no-op: zero EE delta with the gripper open. Counted as stall steps, not as
    # policy steps, the same way mid-episode stalls are.
    # The first chunk is launched in whatever phase the episode starts in, which is always reach.
    for _ in range(min(actor.warmup_hold(), d_now) if delay_for else actor.warmup_hold()):
        hold = np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float32)
        obs, _, terminated, _, info = env.step(hold)
        obs_buf.append(obs)
        tau, qvel = read_tau_qvel(env._env, inner_idx)
        acc.add(tau, qvel, phase="reach" if labeler is not None else "", stalled=True)
        stalls += 1
        if frames is not None:
            frames.append(frame_of(obs))
        if terminated:
            return (bool(info.get("is_success", False)), 0, lat, stalls, acc, len(inner_idx),
                    0.0, phase_steps, chunk_d)      # per-phase energy read off `acc` by caller

    for steps in range(1, max_steps + 1):
        if labeler is not None:
            ph = phase_now(raw_env, labeler)
            phase_steps[ph] += 1
        ta_now = None
        if actor.will_infer():
            if delay_for is not None:
                d_now = delay_for(ph)
            if ta_for is not None:
                ta_now = ta_for(ph)
        t0 = time.perf_counter()
        action, fresh, idx = actor.act(to_batch(stale_obs(obs_buf, d_now), task_text), d_now,
                                       ta_now)
        sync(device)
        if fresh:
            lat.append((time.perf_counter() - t0) * 1000.0)
            stall_per_chunk = max(0, d_now - actor.ta)
            d_chunk = d_now           # the delay this chunk was launched under
            chunk_d[d_now] += 1
        # Staleness actually paid by this action: the launch delay plus its index in the chunk.
        stale_sum += d_chunk + idx
        n_act += 1

        a = action.squeeze(0).cpu().numpy()
        last_gripper = float(a[-1])
        obs, _, terminated, _, info = env.step(a)
        obs_buf.append(obs)
        tau, qvel = read_tau_qvel(env._env, inner_idx)
        acc.add(tau, qvel, phase=ph, stalled=False)
        if frames is not None:
            frames.append(frame_of(obs))

        if terminated:
            success = bool(info.get("is_success", False))
            break

        if fresh and stall_per_chunk:
            hold = np.array([0, 0, 0, 0, 0, 0, last_gripper], dtype=np.float32)
            for _ in range(stall_per_chunk):
                obs, _, terminated, _, info = env.step(hold)
                obs_buf.append(obs)
                tau, qvel = read_tau_qvel(env._env, inner_idx)
                acc.add(tau, qvel, phase=ph, stalled=True)
                stalls += 1
                if frames is not None:
                    frames.append(frame_of(obs))
                if terminated:
                    break
            if terminated:
                success = bool(info.get("is_success", False))
                break
    mean_stale = stale_sum / max(n_act, 1)
    return (success, steps, lat, stalls, acc, len(inner_idx), mean_stale, phase_steps, chunk_d)


def measure_latency_ms(actor, suite, a, max_steps):
    """Median inference latency for this configuration, measured before the sweep starts.

    Measured once rather than per-episode so that d is constant within a cell. A d that drifts
    with machine load would confound staleness with whatever else the box was doing.

    The probe runs the PLAIN chunked actor even when the sweep will use RTC, because RTC's own d
    is what we are trying to compute and the two would be circular. RTC's guidance costs real
    extra time, so under `--rtc` the resolved d is a lower bound; the per-episode `lat_med_ms`
    column records what RTC actually took, and the two should be compared afterwards.
    """
    env = LiberoEnv(task_suite=suite, task_id=a.task_id, task_suite_name=a.suite,
                    obs_type="pixels_agent_pos", observation_width=RES, observation_height=RES,
                    episode_index=0)
    obs, _ = env.reset(seed=a.seed)
    samples = []
    for _ in range(6):
        actor.reset()
        t0 = time.perf_counter()
        act, _, _ = actor.act(to_batch(obs, "probe"))
        sync(a.device)
        samples.append((time.perf_counter() - t0) * 1000.0)
        obs, _, term, _, _ = env.step(act.squeeze(0).cpu().numpy())
        if term:
            break
    env.close()
    return float(np.median(samples[1:] or samples))   # drop the first, it carries warm-up


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--k", type=int, default=1, help="num_steps: flow-matching integration steps")
    p.add_argument("--ta", type=int, default=10, help="n_action_steps: actions per inference")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None,
                   help="default is the suite's cap from lerobot (spatial 280)")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=None,
                   help="base seed; episode n uses seed+n. Without it the policy's sampling noise "
                        "is unseeded and a cell is not reproducible -- see seed_everything().")
    p.add_argument("--async-delay", default="off",
                   help="off = synchronous (what every published eval does); measured = derive "
                        "d from this run's own latency; or a number of MILLISECONDS to impose, "
                        "e.g. from the Jetson grid via policy_client.TableLatency")
    p.add_argument("--res", type=int, default=0,
                   help="resize_imgs_with_padding, the knob on the VLM prefix. 0 keeps the "
                        "checkpoint's own 512. See knob_screen.py for the latency each buys.")
    p.add_argument("--cameras", default="both", choices=list(CAMS),
                   help="drop a camera to halve the vision tokens; agentview = main only, "
                        "wrist = eye-in-hand only")
    p.add_argument("--rtc", default="off", choices=["off", "guided"],
                   help="real-time chunking: condition each chunk on the one it replaces, "
                        "holding the d actions committed during inference fixed. 'guided' is "
                        "inference-time Jacobian guidance and needs no retrained checkpoint. "
                        "This is the only knob that attacks staleness rather than latency.")
    p.add_argument("--rtc-weight", type=float, default=10.0,
                   help="RTC max_guidance_weight: how hard the new chunk is pulled toward the "
                        "old one. The continuous knob inside RTC.")
    p.add_argument("--rtc-schedule", default=None,
                   choices=["ZEROS", "ONES", "LINEAR", "EXP"],
                   help="how the guidance weight falls off past the d committed actions. ZEROS "
                        "holds only those and guides nothing else, which separates the hard "
                        "prefix from the soft continuity pull; ONES holds everything to the "
                        "horizon. Default is the RTCConfig default, LINEAR.")
    p.add_argument("--dtype", default="", choices=["", "float16", "bfloat16"],
                   help="cast the policy weights. fp16 cuts the AGX prefix 185.7 -> 48.2 ms "
                        "(d=4 -> d=1); this flag exists to price its accuracy cost in sim.")
    p.add_argument("--sparsity", default="",
                   help="magnitude-prune Linear weights: a fraction in [0,1) or '2:4'. "
                        "Accuracy knob only; see sim/compress.py.")
    p.add_argument("--wbits", type=int, default=0,
                   help="fake per-channel symmetric weight quantization to this many bits")
    p.add_argument("--svd-seed", type=int, default=0,
                   help="seed for GLUESTICK's randomized SVD; fixes the correction bank")
    p.add_argument("--rank", type=int, default=0,
                   help="GLUESTICK correction rank; needs --sparsity. rank=0 is the pruned model "
                        "and full rank reconstructs dense, so this interpolates between them. "
                        "Unlike --sparsity its cost is REAL extra matmul, so it moves latency too.")
    p.add_argument("--vlm-layers", type=int, default=0,
                   help="truncate the VLM and the action expert to their first N layers (0 = all "
                        "16). Early exit without the multi-exit training DeeR-VLA needs, and the "
                        "only knob here that scales both the prefix and the per-step expert.")
    p.add_argument("--phase-ta-hi", default=None,
                   help="run --ta-hi during this phase and --ta-lo elsewhere; shares --dose")
    p.add_argument("--ta-lo", type=int, default=10)
    p.add_argument("--ta-hi", type=int, default=40)
    p.add_argument("--phase-hi", default=None,
                   help="inject the HIGH delay only during this task phase (reach/grasp/transport/"
                        "place/release/retreat), the low one elsewhere. 'all' means high "
                        "everywhere and 'none' means low everywhere -- the two uniform controls. "
                        "Needs --d-lo and --d-hi in MILLISECONDS. This is the test of H1's phase "
                        "clause: if some phases tolerate delay and others do not, a phase-aware "
                        "controller has something to do.")
    p.add_argument("--dose", type=int, default=0,
                   help="cap the HIGH delay at this many chunk launches inside the phase (0 = no "
                        "cap, the whole phase). A fixed dose is what makes phases of very "
                        "different duration comparable.")
    p.add_argument("--d-lo", type=float, default=100.0, help="low delay, ms")
    p.add_argument("--d-hi", type=float, default=700.0, help="high delay, ms")
    p.add_argument("--video-dir", default=None,
                   help="write an mp4 per recorded episode here; shows exactly the frames the "
                        "policy was given, both cameras side by side")
    p.add_argument("--video-episodes", type=int, default=1,
                   help="how many of the episodes to record (rendering costs time)")
    p.add_argument("--out", default="results/libero_rollouts.csv")
    a = p.parse_args()

    suite = _get_suite(a.suite)
    task = suite.get_task(a.task_id)
    max_steps = a.max_steps or TASK_SUITE_MAX_STEPS.get(a.suite, 300)
    dt = 1.0 / 20.0

    print(f"{a.suite}[{a.task_id}]  {task.language}")
    print(f"K={a.k}  T_a={a.ta}  res={a.res or 'ckpt'}  cameras={a.cameras}  rtc={a.rtc}  "
          f"device={a.device}  async={a.async_delay}  max_steps={max_steps}  "
          f"episodes={a.episodes}")

    rtc = None if a.rtc == "off" else a.rtc
    policy, pre, post = load_policy(a.k, a.ta, a.device, res=a.res or None, rtc=rtc,
                                    rtc_weight=a.rtc_weight, rtc_sched=a.rtc_schedule,
                                    vlm_layers=a.vlm_layers or None,
                                    dtype=a.dtype or None,
                                    sparsity=a.sparsity or None, wbits=a.wbits,
                                    rank=a.rank, svd_seed=a.svd_seed)
    drop = CAMS[a.cameras]

    # Resolve the delay once, before any episode, so every episode in a cell pays the same d.
    delay_ms, d = 0.0, 0
    if a.async_delay != "off":
        if a.async_delay == "measured":
            if rtc:
                # `select_action` refuses to run with RTC on, so the probe cannot use it; and RTC
                # is only ever compared against a plain cell at the SAME d, so re-deriving d per
                # configuration would break the comparison anyway. Pass the delay explicitly.
                raise SystemExit("--rtc needs an explicit --async-delay in ms, not 'measured': "
                                 "RTC is compared against plain chunking at a fixed d.")
            delay_ms = measure_latency_ms(
                QueuedPolicy(policy, pre, post, a.ta, drop), suite, a, max_steps)
        else:
            delay_ms = float(a.async_delay)
        d = int(math.ceil(delay_ms / (dt * 1000.0)))
        print(f"async: L={delay_ms:.1f} ms -> d={d} steps (dt={dt * 1000:.1f} ms); "
              f"stall/chunk = max(0, d - T_a) = {max(0, d - a.ta)}")

    class DelayPlan:
        r"""`hi` for at most `dose` chunks launched inside `phase`, `lo` otherwise.

        Without a dose the comparison is unfair in a way that is partly circular: a high delay
        during reach prevents the grasp, so the episode never leaves reach and accumulates 28
        chunks of it, while place only ever sees 1.6. Worse, grasp (4.6 steps) and transport (5.0)
        are shorter than one 10-step chunk, so most episodes never launch a chunk inside them at
        all and their 9/10 means "barely tested", not "tolerant". A fixed dose makes every phase
        pay the same number of stale chunks, which is what isolates per-chunk sensitivity from
        exposure."""

        def __init__(self, phase, lo, hi, dose):
            self.phase, self.lo, self.hi, self.dose = phase, lo, hi, dose
            self.used = 0

        def reset(self):
            self.used = 0

        def __call__(self, ph):
            if self.phase == "all":
                return self.hi
            if self.phase == "none":
                return self.lo
            if ph == self.phase and (not self.dose or self.used < self.dose):
                self.used += 1
                return self.hi
            return self.lo

    # Per-phase delay. d_lo/d_hi are converted once, here, so the step loop only ever sees steps.
    delay_for, d_max = None, d
    if a.phase_hi is not None:
        from phases import PHASES
        if a.phase_hi not in PHASES + ["all", "none"]:
            raise SystemExit(f"--phase-hi must be one of {PHASES + ['all', 'none']}")
        lo = int(math.ceil(a.d_lo / (dt * 1000.0)))
        hi = int(math.ceil(a.d_hi / (dt * 1000.0)))
        d_max = max(lo, hi)
        delay_for = DelayPlan(a.phase_hi, lo, hi, a.dose)
        d = hi                          # the row's headline d; mean_staleness carries the realised one
        print(f"phase delay: d={hi} ({a.d_hi:.0f} ms) during '{a.phase_hi}', "
              f"d={lo} ({a.d_lo:.0f} ms) elsewhere")

    # Per-phase HORIZON. Same plan object as the delay -- it is unit-agnostic -- and it shares
    # --dose for the same reason: without one, a phase that blocks progress accumulates far more
    # affected chunks than a phase the arm passes straight through, and the comparison measures
    # exposure rather than sensitivity.
    ta_for = None
    if a.phase_ta_hi is not None:
        from phases import PHASES
        if a.phase_ta_hi not in PHASES + ["all", "none"]:
            raise SystemExit(f"--phase-ta-hi must be one of {PHASES + ['all', 'none']}")
        ta_for = DelayPlan(a.phase_ta_hi, a.ta_lo, a.ta_hi, a.dose)
        a.ta = a.ta_lo                  # the actor starts at the low horizon
        print(f"phase horizon: T_a={a.ta_hi} during '{a.phase_ta_hi}', "
              f"T_a={a.ta_lo} elsewhere (dose={a.dose or 'none'})")
        if d + max(a.ta_lo, a.ta_hi) > 50:
            raise SystemExit(f"RTC needs d + T_a <= 50: {d} + {max(a.ta_lo, a.ta_hi)}")

    actor = (RtcPolicy(policy, pre, post, a.ta, d, drop) if rtc
             else QueuedPolicy(policy, pre, post, a.ta, drop))
    if rtc and d == 0:
        print("note: RTC at d=0 has nothing committed to hold fixed, so it reduces to plain "
              "chunking with a continuity pull. The interesting cells are d > 0.")

    run_id = time.strftime("%Y%m%d_%H%M%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    check_out_header(out, FIELDS)
    new = not out.exists()
    f = out.open("a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    n_ok = 0
    for ep in range(a.episodes):
        # episode_index selects which init state the env starts from, so the same ep index is the
        # same initial condition at every K. That makes the K comparison paired.
        # obs_type must be pixels_agent_pos: the default "pixels" drops robot_state entirely,
        # and the policy needs the 8-D observation.state built from it.
        env = LiberoEnv(task_suite=suite, task_id=a.task_id, task_suite_name=a.suite,
                        obs_type="pixels_agent_pos",
                        observation_width=RES, observation_height=RES,
                        episode_index=ep, episode_length=max_steps)
        t0 = time.time()
        frames = [] if (a.video_dir and ep < a.video_episodes) else None
        ep_seed = None if a.seed is None else a.seed + ep
        if delay_for is not None:
            delay_for.reset()           # the dose is per episode, not per run
        if ta_for is not None:
            ta_for.reset()
            actor.ta = a.ta_lo          # a new episode starts at the low horizon
        ok, steps, lat, stalls, acc, n_j, mean_stale, ph_steps, ch_d = run_episode(
            env, actor, task.language, max_steps, a.device, dt, d,
            frames=frames, seed=ep_seed, delay_for=delay_for, d_max=d_max, ta_for=ta_for)
        n_ok += ok
        row = dict(run_id=run_id, device=a.device, suite=a.suite, task_id=a.task_id,
                   episode=ep, init_state=ep, seed="" if ep_seed is None else ep_seed,
                   k=a.k, ta=a.ta, res=a.res or int(policy.config.resize_imgs_with_padding[0]),
                   cameras=a.cameras, vlm_layers=a.vlm_layers or 16,
                   dtype=a.dtype or "float32",
                   compress="+".join(x for x in [
                       (f"sp{a.sparsity}" + (f"r{a.rank}" if a.rank else "")) if a.sparsity else "",
                       f"w{a.wbits}" if a.wbits else ""] if x) or "dense",
                   rtc=a.rtc,
                   rtc_sched=(a.rtc_schedule or "LINEAR") if rtc else "",
                   rtc_weight=a.rtc_weight if rtc else "",
                   phase_hi=a.phase_hi or "", phase_ta_hi=a.phase_ta_hi or "",
                   ta_lo="" if a.phase_ta_hi is None else a.ta_lo,
                   ta_hi="" if a.phase_ta_hi is None else a.ta_hi,
                   dose="" if (a.phase_hi is None and a.phase_ta_hi is None) else a.dose,
                   d_lo="" if a.phase_hi is None else a.d_lo,
                   d_hi="" if a.phase_hi is None else a.d_hi,
                   phase_steps="|".join(f"{k}:{v}" for k, v in sorted(ph_steps.items())),
                   chunk_d="|".join(f"{k}:{v}" for k, v in sorted(ch_d.items())),
                   e_act_by_phase="|".join(
                       f"{k}:{e:.2f}:{s:.2f}:{st}:{s2:.1f}:{em:.2f}"
                       for k, (e, s, st, s2, em)
                       in sorted(acc.phase_energy(spec=DEFAULT_SPEC, n_joints=n_j).items())),
                   async_mode=a.async_delay, delay_ms=round(delay_ms, 1), d=d,
                   mean_staleness=round(mean_stale, 2), success=int(ok), steps=steps,
                   n_infer=len(lat), stall_steps=stalls,
                   lat_med_ms=round(float(np.median(lat)), 2) if lat else "",
                   lat_p99_ms=round(float(np.percentile(lat, 99)), 2) if lat else "",
                   wall_s=round(time.time() - t0, 1), task=task.language)
        row.update({k: v for k, v in acc.as_row(spec=DEFAULT_SPEC, n_joints=n_j).items()
                    if k in FIELDS})
        w.writerow(row)
        f.flush()
        if frames:
            import imageio.v3 as iio
            vd = Path(a.video_dir)
            vd.mkdir(parents=True, exist_ok=True)
            # The knob has to be in the filename. Without it every cell of a sweep collapses
            # onto two names (..._ok.mp4 and ..._fail.mp4) and silently overwrites the last one,
            # which is exactly what a comparison set must not do.
            knob = "_".join(x for x in [
                row["compress"] if row["compress"] != "dense" else "",
                f"d{a.d_hi:.0f}@{a.phase_hi}" if a.phase_hi else "",
                f"ta{a.ta_hi}@{a.phase_ta_hi}" if a.phase_ta_hi else "",
                f"{a.dtype}" if a.dtype else ""] if x).replace(":", "").replace(".", "")
            name = (f"{a.suite}_t{a.task_id}_k{a.k}_ta{a.ta}"
                    f"{'_' + knob if knob else '_dense'}_s{a.seed}_ep{ep}"
                    f"_{'ok' if ok else 'fail'}.mp4")
            iio.imwrite(vd / name, np.stack(frames), fps=20, codec="libx264")
            print(f"       video -> {vd / name}  ({len(frames)} frames)")
        env.close()
        print(f"  ep {ep:<3} {'OK ' if ok else 'fail'} steps={steps:<4} "
              f"{('chunks@d=' + row['chunk_d'] + ' ') if ch_d else ''}infer={len(lat):<4} "
              f"stall={stalls:<4} stale={mean_stale:5.1f} L_med={np.median(lat):6.1f} ms  "
              f"E_act={row['e_actuator_j']:7.1f} J  {time.time() - t0:5.1f}s")

    f.close()
    print(f"\nsuccess {n_ok}/{a.episodes}   wrote {out}")


if __name__ == "__main__":
    main()
