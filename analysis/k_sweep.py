"""Offline K-sweep for the LoopWatt Diffusion Policy (stage 2: policy quality profile).

The checkpoint was trained with a 100-step DDPM schedule. At inference we swap in a DDIM scheduler with
the same betas and run K in {4, 8, 16, 32}, against DDIM-100 as the reference (and the original
100-step DDPM sampler as an extra row, "ddpm"). No retraining.

For each sampled frame of each episode, every K starts from the SAME initial noise, so differences
between K come from the number of denoising steps only. We report two errors per (K, phase):

  e_den : distance to the reference sample (deterministic DDIM, 100 steps, same noise). Pure denoising fidelity,
          independent of how well the policy was trained. This is the proposal's e_den.
  e_gt  : distance to the recorded demo actions. Includes policy error.

Both are also reported per execution delay d (the new chunk starts at index d, see P1 guide §2) and
execution horizon T_a, i.e. the error over the actions that would actually be executed:
pred[d : d + T_a] vs truth[d : d + T_a]. That is the staleness half of the quality profile.

Errors are mean absolute error per joint in the dataset's units (degrees for the arm joints, gripper %),
plus the same in normalized units so joints are comparable.

Phases come from a simple rule-based detector on the recorded state (gripper + joint speed). It is a
heuristic: check it on a couple of episodes with --plot-phases before trusting per-phase numbers.

Run (Mac, MPS):
  python analysis/k_sweep.py --episodes 4 17 30 43 56 --stride 6 --out results/k_sweep.csv
Run on the Jetson (lw310 env): add --device cuda. Don't run during arm trials or benchmarks (one GPU job).

NOTE: loopwatt/loopwatt_peg_diffusion was trained on all 65 episodes (train_config has no episode
filter), so there is no true held-out set. e_den is unaffected; e_gt is optimistic (in-distribution).
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

GRIPPER = 5  # index of the gripper in state/action (SO-100: 5 arm joints + gripper)
PHASES = ["approach", "grasp", "transport", "insert", "release", "retreat"]


# ----------------------------------------------------------------------------- phase detector
def label_phases(state: np.ndarray, fps: int, grasp_win_s: float = 0.5,
                 release_margin: float | None = None) -> list[str]:
    """Rule-based phase labels for one episode from its state trajectory (T, 6).

    Gripper on this dataset (SO-100, %): ~1 at rest, ~35-45 open, ~15-20 holding the peg.
    Events: t_open = first g > OPEN; t_grip = first g < HOLD after t_open (closes on the peg);
            t_rel = first g > RELEASE after t_grip (opens to let go).
    approach  : start .. t_grip - w        (idle, reach, open)
    grasp     : t_grip - w .. t_grip + w
    transport : holding, up to the last fast segment
    insert    : holding, after the arm's last fast motion (slow final descent / mating) .. t_rel
    release   : t_rel .. t_rel + w
    retreat   : afterwards (return to rest)

    release_margin: None keeps the fixed RELEASE threshold (v1 peg scene, holding ~15-20). Set it for a
    scene whose grip closes further (v2 hex peg holds at ~9): release = first g > holding level + margin.
    """
    OPEN, HOLD, RELEASE, FAST = 30.0, 25.0, 28.0, 35.0  # gripper %, gripper %, gripper %, deg/s
    T = len(state)
    g = state[:, GRIPPER]
    speed = np.r_[0.0, np.linalg.norm(np.diff(state[:, :GRIPPER], axis=0), axis=1)] * fps
    k = max(1, fps // 5)
    speed = np.convolve(speed, np.ones(k) / k, mode="same")
    w = int(grasp_win_s * fps)
    labels = ["approach"] * T
    opened = np.flatnonzero(g > OPEN)
    if len(opened) == 0:
        return labels
    t_open = opened[0]
    closing = np.flatnonzero(g[t_open:] < HOLD)
    if len(closing) == 0:
        return labels
    t_grip = t_open + closing[0]
    if release_margin is not None:
        RELEASE = float(np.median(g[t_grip + w: t_grip + w + fps])) + release_margin
    rel = np.flatnonzero(g[t_grip + w:] > RELEASE)
    t_rel = t_grip + w + rel[0] if len(rel) else T
    hold = np.arange(t_grip + w, t_rel)
    fast = hold[speed[hold] > FAST] if len(hold) else hold
    t_ins = fast[-1] + 1 if len(fast) else t_grip + w
    for t in range(T):
        if t < t_grip - w:
            labels[t] = "approach"
        elif t < t_grip + w:
            labels[t] = "grasp"
        elif t < t_ins:
            labels[t] = "transport"
        elif t < t_rel:
            labels[t] = "insert"
        elif t < t_rel + w:
            labels[t] = "release"
        else:
            labels[t] = "retreat"
    return labels


# ----------------------------------------------------------------------------- sampling
def make_scheduler(cfg, kind: str):
    kw = dict(
        num_train_timesteps=cfg.num_train_timesteps,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        beta_schedule=cfg.beta_schedule,
        clip_sample=cfg.clip_sample,
        clip_sample_range=cfg.clip_sample_range,
        prediction_type=cfg.prediction_type,
    )
    return DDPMScheduler(**kw) if kind == "DDPM" else DDIMScheduler(**kw)


@torch.no_grad()
def sample_full_horizon(policy: DiffusionPolicy, batch: dict, noise: torch.Tensor, scheduler, k: int):
    """Full horizon (B, H, A) in normalized units, conditioning computed once by the caller."""
    model = policy.diffusion
    model.noise_scheduler = scheduler
    model.num_inference_steps = k
    return model.conditional_sample(noise.shape[0], global_cond=batch["_global_cond"], noise=noise)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="loopwatt/loopwatt_peg_diffusion")
    p.add_argument("--dataset", default="loopwatt/loopwatt_peg_clean")
    p.add_argument("--episodes", type=int, nargs="+", default=[4, 17, 30, 43, 56])
    p.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--ref-k", type=int, default=100, help="reference: deterministic DDIM with this many steps")
    p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 5, 8])
    p.add_argument("--tas", type=int, nargs="+", default=[8, 16])
    p.add_argument("--stride", type=int, default=6, help="evaluate every Nth frame")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    p.add_argument("--out", default="results/k_sweep.csv")
    p.add_argument("--max-batches", type=int, default=0, help="debug: stop after N batches")
    args = p.parse_args()
    dev = torch.device(args.device)

    # policy + its own normalization (from the checkpoint, not recomputed)
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = args.device
    policy = DiffusionPolicy.from_pretrained(args.policy, config=cfg).to(dev).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=args.policy, preprocessor_overrides={"device_processor": {"device": args.device}}
    )
    H, n_obs = cfg.horizon, cfg.n_obs_steps
    start = n_obs - 1  # index of the current step inside the predicted horizon
    max_ahead = H - start  # actions available from the current step on
    combos = [(d, ta) for d in args.delays for ta in args.tas if d + ta <= max_ahead]
    print(f"horizon={H} n_obs={n_obs} -> {max_ahead} actions from now; (d, T_a) combos: {combos}")

    meta = LeRobotDatasetMetadata(args.dataset)
    ds = LeRobotDataset(
        args.dataset, episodes=args.episodes, delta_timestamps=resolve_delta_timestamps(cfg, meta)
    )
    fps = meta.fps

    # phase labels per episode from the recorded state
    df = ds.hf_dataset.select_columns(["episode_index", "frame_index", OBS_STATE]).to_pandas()
    ep_idx = df["episode_index"].to_numpy().astype(int)
    fr_idx = df["frame_index"].to_numpy().astype(int)
    st = np.stack([np.asarray(s, dtype=np.float32) for s in df[OBS_STATE]])
    assert len(df) == len(ds), "hf_dataset rows must line up with dataset indices"
    phase_of: dict[tuple[int, int], str] = {}
    for e in args.episodes:
        m = ep_idx == e
        order = np.argsort(fr_idx[m])
        labels = label_phases(st[m][order], fps)
        for f, lab in zip(fr_idx[m][order], labels, strict=True):
            phase_of[(int(e), int(f))] = lab

    # frames to evaluate: every stride-th frame with a full future window (no padded actions)
    rows = [i for i in range(len(ds)) if fr_idx[i] % args.stride == 0]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, rows), batch_size=args.batch_size)
    act_std = torch.as_tensor(meta.stats[ACTION]["std"], dtype=torch.float32)

    ref_sched = make_scheduler(cfg, "DDPM")
    ddim = make_scheduler(cfg, "DDIM")
    gen = torch.Generator().manual_seed(args.seed)
    recs = []  # one dict per (frame, K)
    t0 = time.time()
    for bi, raw in enumerate(loader):
        if args.max_batches and bi >= args.max_batches:
            break
        pad = raw.get(f"{ACTION}_is_pad")
        e_b, f_b = raw["episode_index"].tolist(), raw["frame_index"].tolist()
        truth = raw[ACTION][:, start:]  # (B, max_ahead, A) dataset units
        batch = pre(raw)
        imgs = torch.stack([batch[k] for k in cfg.image_features], dim=-4)
        cond_in = {OBS_STATE: batch[OBS_STATE], OBS_IMAGES: imgs}
        batch["_global_cond"] = policy.diffusion._prepare_global_conditioning(cond_in)
        B = truth.shape[0]
        noise = torch.randn(B, H, cfg.action_feature.shape[0], generator=gen).to(dev)

        def to_units(a_norm):
            out = post(a_norm[:, start:])
            return out.detach().float().cpu()

        # reference: deterministic DDIM with ref_k steps (DDPM adds fresh noise every step, so it is not a
        # clean fixed point; it is still reported as its own row, "ddpm")
        ref = to_units(sample_full_horizon(policy, batch, noise, ddim, args.ref_k))
        valid = ~pad[:, start:].cpu() if pad is not None else torch.ones(B, max_ahead, dtype=torch.bool)
        for k in args.ks + [args.ref_k, "ddpm"]:
            if k == args.ref_k:
                pred = ref
            elif k == "ddpm":
                pred = to_units(sample_full_horizon(policy, batch, noise, ref_sched, cfg.num_train_timesteps))
            else:
                pred = to_units(sample_full_horizon(policy, batch, noise, ddim, k))
            for j in range(B):
                rec = dict(episode=e_b[j], frame=f_b[j], phase=phase_of.get((e_b[j], f_b[j]), "?"), k=k,
                           sched="DDPM" if k == "ddpm" else "DDIM")
                for d, ta in combos:
                    sl = slice(d, d + ta)
                    if not bool(valid[j, sl].all()):
                        continue
                    diff_gt = (pred[j, sl] - truth[j, sl].float()).abs()
                    diff_ref = (pred[j, sl] - ref[j, sl]).abs()
                    rec[f"gt_d{d}_ta{ta}"] = diff_gt.mean().item()
                    rec[f"gtn_d{d}_ta{ta}"] = (diff_gt / act_std).mean().item()
                    rec[f"den_d{d}_ta{ta}"] = diff_ref.mean().item()
                    rec[f"denn_d{d}_ta{ta}"] = (diff_ref / act_std).mean().item()
                recs.append(rec)
        done = min((bi + 1) * args.batch_size, len(rows))
        print(f"{done}/{len(rows)} frames  {time.time() - t0:.0f}s", flush=True)

    # ---- write per-frame records and a per-(K, phase) summary
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in recs for k in r})
    head = ["episode", "frame", "phase", "k", "sched"]
    keys = head + [k for k in keys if k not in head]
    with open(out.with_name(out.stem + "_frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)

    metrics = [k for k in keys if k not in head]
    summary = []
    for k in args.ks + [args.ref_k, "ddpm"]:
        for ph in PHASES + ["all"]:
            sel = [r for r in recs if r["k"] == k and (ph == "all" or r["phase"] == ph)]
            if not sel:
                continue
            row = dict(k=k, phase=ph, n=len(sel))
            for m in metrics:
                v = [r[m] for r in sel if m in r and not math.isnan(r[m])]
                row[m] = round(float(np.mean(v)), 4) if v else ""
            summary.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "phase", "n"] + metrics)
        w.writeheader()
        w.writerows(summary)

    # console view: d=0, T_a=16
    m_gt, m_den = "gtn_d0_ta16", "denn_d0_ta16"
    print(f"\nnormalized MAE over the executed chunk (d=0, T_a=16). e_den vs DDIM-{args.ref_k}, e_gt vs demo")
    print(f"{'K':>4} " + " ".join(f"{ph:>18}" for ph in PHASES + ['all']))
    for k in args.ks + [args.ref_k, "ddpm"]:
        cells = []
        for ph in PHASES + ["all"]:
            r = next((s for s in summary if s["k"] == k and s["phase"] == ph), None)
            cells.append(f"{r[m_den]!s:>8}/{r[m_gt]!s:<9}" if r else f"{'-':>18}")
        print(f"{k!s:>4} " + " ".join(cells))
    print(f"\nwrote {out} and {out.with_name(out.stem + '_frames.csv')}")


if __name__ == "__main__":
    main()
