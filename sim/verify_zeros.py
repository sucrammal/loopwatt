r"""B4a: is `--rtc-schedule ZEROS` at K=1 really identical to plain sampling at offset d?

WHY THIS MATTERS MORE THAN IT LOOKS. The session's headline -- that the usable inference-delay
budget is ~500 ms rather than ~100 ms -- rests on attributing a 0/10 -> 7/10 swing at d=7 to chunk
RE-INDEXING rather than to RTC's guidance. The argument is arithmetic:

  `prefix_attention_schedule=ZEROS` sets `weights[:min(d, horizon)] = 1` and zero elsewhere, so the
  executed window (indices d .. d+T_a-1) has weight zero. The guidance correction is
  `grad(x1_t, x_t, grad_outputs=err)` with `err = (prev - x1_t) * weights`, and because
  `x_t.requires_grad_(True)` is set only AFTER v_t is computed, `dx1_t/dx_t` is the identity, so the
  correction equals `err` elementwise -- zero wherever the weights are zero. At K=1 there is a
  single Euler step, so the network never sees a modified `x_t` either.

If that is right, the executed window is bit-for-bit what plain sampling would have produced, and
the entire effect is that we executed index d instead of index 0. If it is wrong -- if guidance
leaks into the executed window somehow -- then the attribution is wrong and the 500 ms figure needs
re-deriving.

TWO-SIDED, so it cannot pass vacuously. A test that only checks "the executed window is unchanged"
would also pass if the guidance machinery never ran at all (e.g. `prev_chunk_left_over=None` short-
circuits it). So we also require the PINNED window (indices 0 .. d-1) to CHANGE. Guidance live
there, dead in the window we execute, is the claim.

K>1 is checked too, as a control in the opposite direction: with more than one Euler step the
network does see the modified `x_t`, so the executed window SHOULD diverge. If it does not, the
"K=1 only" part of the explanation is wrong.

  LIBERO_CONFIG_PATH=.libero .venv/bin/python verify_zeros.py
"""

import argparse

import numpy as np
import torch

from lerobot.sim.integrations.libero import LiberoEnv, _get_suite
from libero_rollout import RES, load_policy, sync, to_batch


def chunk_with(policy, batch, noise, device, **rtc_kw):
    """One chunk in model space. `no_grad`, never `inference_mode`: guided RTC calls
    `x_t.requires_grad_(True)` inside `enable_grad`, and an inference-mode tensor cannot be made
    to require grad."""
    with torch.no_grad():
        out = policy.predict_action_chunk(dict(batch), noise=noise.clone(), **rtc_kw)
    sync(device)
    return out.detach().float().cpu().numpy()[0]        # (chunk, 7)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--d", type=int, default=7, help="inference delay in control steps")
    p.add_argument("--ta", type=int, default=10, help="execution horizon")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    p.add_argument("--n-obs", type=int, default=20,
                   help="frozen observations to test; each is a separate trial")
    p.add_argument("--stride", type=int, default=6, help="env steps between frozen observations")
    p.add_argument("--tol", type=float, default=1e-5,
                   help="max abs difference accepted as identical in the executed window")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    suite = _get_suite(a.suite)
    task = suite.get_task(a.task_id)
    env = LiberoEnv(task_suite=suite, task_id=a.task_id, task_suite_name=a.suite,
                    obs_type="pixels_agent_pos", observation_width=RES, observation_height=RES,
                    episode_index=0)
    obs, _ = env.reset(seed=a.seed)

    # RTC on, ZEROS: the configuration whose equivalence we are testing.
    policy, pre, post = load_policy(1, a.ta, a.device, rtc="guided", rtc_sched="ZEROS")
    chunk_size = int(policy.config.chunk_size)
    if a.d + a.ta > chunk_size:
        raise SystemExit(f"d + T_a must be <= chunk_size: {a.d} + {a.ta} > {chunk_size}")

    # Collect frozen observations along a real trajectory, so they are mid-task rather than all
    # the reset pose. The driving policy is this one at K=1, which is also the cheapest.
    batches, prevs = [], []
    policy.reset()
    for i in range(a.n_obs * a.stride):
        b = pre(to_batch(obs, task.language))
        if i % a.stride == 0:
            batches.append(b)
        with torch.no_grad():
            act = policy.predict_action_chunk(dict(b))
        sync(a.device)
        if i % a.stride == 0:
            prevs.append(act.detach().clone())          # a plausible previous chunk, model space
        obs, _, term, _, _ = env.step(post(act[:, 0]).squeeze(0).cpu().numpy())
        if term:
            break
    env.close()
    n = min(len(batches), len(prevs))
    print(f"{a.suite}[{a.task_id}]  {n} frozen observations, d={a.d}, T_a={a.ta}, "
          f"tol={a.tol:g}\n")

    g = torch.Generator(device="cpu").manual_seed(a.seed)
    print(f"{'K':>3} {'exec |diff|max':>15} {'exec |diff|mean':>16} "
          f"{'pinned |diff|max':>17} {'verdict':>26}")
    rows = []
    for k in a.ks:
        policy.config.num_steps = k
        exec_max, exec_mean, pin_max = [], [], []
        for i in range(n):
            noise = torch.randn((1, chunk_size, int(policy.config.max_action_dim)),
                                generator=g).to(a.device)
            # Shift the previous chunk the way RtcPolicy does: its index 0 is this chunk's T_a.
            prev = prevs[i][:, a.ta:]

            policy.config.rtc_config.enabled = True
            policy.init_rtc_processor()
            with_rtc = chunk_with(policy, batches[i], noise, a.device, inference_delay=a.d,
                                  prev_chunk_left_over=prev, execution_horizon=a.ta)

            policy.config.rtc_config.enabled = False
            policy.init_rtc_processor()
            plain = chunk_with(policy, batches[i], noise, a.device)

            w = slice(a.d, a.d + a.ta)                  # the window we actually execute
            exec_max.append(float(np.abs(with_rtc[w] - plain[w]).max()))
            exec_mean.append(float(np.abs(with_rtc[w] - plain[w]).mean()))
            pin_max.append(float(np.abs(with_rtc[:a.d] - plain[:a.d]).max()))

        em, ea, pm = max(exec_max), float(np.mean(exec_mean)), max(pin_max)
        identical = em <= a.tol
        guided = pm > a.tol
        verdict = ("identical + guidance live" if identical and guided else
                   "identical BUT GUIDANCE DEAD" if identical else
                   "DIVERGES (expected at K>1)" if k > 1 else "DIVERGES -- claim is wrong")
        rows.append((k, em, ea, pm, identical, guided))
        print(f"{k:>3} {em:>15.3e} {ea:>16.3e} {pm:>17.3e} {verdict:>26}")

    policy.config.rtc_config.enabled = True
    policy.init_rtc_processor()

    print("\n=== B4a ===")
    k1 = next((r for r in rows if r[0] == 1), None)
    if k1 is None:
        print("  INCONCLUSIVE: K=1 was not in --ks, and the claim is specifically about K=1.")
        return
    _, em, _, pm, identical, guided = k1
    print(f"  K=1 executed window identical:  {'yes' if identical else 'NO'} "
          f"(max |diff| {em:.3e} vs tol {a.tol:g})")
    print(f"  K=1 pinned window changed:      {'yes' if guided else 'NO'} "
          f"(max |diff| {pm:.3e})")
    if identical and guided:
        print("  PASS -- guidance is live on the pinned prefix and provably absent from the window\n"
              "  we execute. The d=7 recovery is attributable to chunk re-indexing, not to RTC,\n"
              "  and the ~500 ms delay budget stands.")
    elif identical and not guided:
        print("  FAIL (vacuous) -- the windows match because the guidance never ran at all. The\n"
              "  test proves nothing; check prev_chunk_left_over and the schedule.")
    else:
        print("  FAIL -- guidance reaches the executed window at K=1, so the re-indexing\n"
              "  attribution is wrong and every number resting on it needs re-deriving.")
    hi = [r for r in rows if r[0] > 1]
    if hi:
        div = all(r[1] > a.tol for r in hi)
        print(f"  K>1 diverges as predicted:      {'yes' if div else 'NO -- the K=1-only part of '
                                                   'the explanation is wrong'}")


if __name__ == "__main__":
    main()
