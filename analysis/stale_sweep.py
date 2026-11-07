"""Joint denoising + staleness error, measured against the policy's own fresh output (stage 2).

Fixes the proposal's Eqn 1 mismatch (Shawn): e_den was measured against the policy's full-K output,
e_stale against the demonstrations, so one budget could not bound both. Here both use ONE reference:

    ref(t+d)  = policy at K_ref (deterministic DDIM) from the observation at t+d, actions [0, T_a)
    pred(t,K) = policy at K from the observation at t, actions [d, d+T_a)      (chunk is d steps late)
    e(K, d, T_a) = normalized MAE(pred(t,K)[d:d+T_a], ref(t+d)[0:T_a])

e(K, 0) is pure denoising error; e(K_ref, d) is pure staleness; the general cell is the joint error the
controller actually pays. Every K and every ref share the same starting noise per frame, so differences
come from K and d only. Error vs the demonstration is still reported (gt_*) as a policy-quality check,
but it is NOT what the controller budgets.

Run (Mac, MPS, ~25-35 min):
  python analysis/stale_sweep.py --policy loopwatt/loopwatt_peg_diffusion_h64 --out results/stale_sweep_h64.csv
Then join with the hardware grid:  python analysis/join_table.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from k_sweep import PHASES, label_phases, make_scheduler  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="loopwatt/loopwatt_peg_diffusion_h64")
    p.add_argument("--dataset", default="loopwatt/loopwatt_peg_clean")
    p.add_argument("--episodes", type=int, nargs="+", default=[4, 17, 30, 43, 56])
    p.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--ref-k", type=int, default=32, help="reference K (DDIM); K=32 is within 0.004 of K=100")
    p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 12, 16])
    p.add_argument("--tas", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    p.add_argument("--out", default="results/stale_sweep_h64.csv")
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--release-margin", type=float, default=None,
                   help="phase labels: release = holding gripper level + margin (v2 slot scene: 6)")
    a = p.parse_args()
    dev = torch.device(a.device)

    cfg = PreTrainedConfig.from_pretrained(a.policy)
    cfg.device = a.device
    policy = DiffusionPolicy.from_pretrained(a.policy, config=cfg).to(dev).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.policy,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    H, start = cfg.horizon, cfg.n_obs_steps - 1
    dmax, tamax = max(a.delays), max(a.tas)
    assert dmax + tamax <= H - start, f"d+T_a={dmax + tamax} exceeds usable horizon {H - start}"
    meta = LeRobotDatasetMetadata(a.dataset)
    ds = LeRobotDataset(a.dataset, episodes=a.episodes, delta_timestamps=resolve_delta_timestamps(cfg, meta))
    df = ds.hf_dataset.select_columns(["episode_index", "frame_index", OBS_STATE]).to_pandas()
    ep = df["episode_index"].to_numpy().astype(int)
    fr = df["frame_index"].to_numpy().astype(int)
    st = np.stack([np.asarray(s, dtype=np.float32) for s in df[OBS_STATE]])
    assert len(df) == len(ds)
    phase_of, last_frame = {}, {}
    for e in a.episodes:
        m = ep == e
        o = np.argsort(fr[m])
        last_frame[e] = int(fr[m].max())
        for f, lab in zip(fr[m][o], label_phases(st[m][o], meta.fps, release_margin=a.release_margin), strict=True):
            phase_of[(e, int(f))] = lab
    # anchor frames: every stride-th frame whose t+dmax (and a full future window) stays in the episode
    rows = [i for i in range(len(ds)) if fr[i] % a.stride == 0 and fr[i] + dmax + tamax <= last_frame[ep[i]]]
    act_std = torch.as_tensor(meta.stats[ACTION]["std"], dtype=torch.float32)
    ddim = make_scheduler(cfg, "DDIM")
    model = policy.diffusion
    model.noise_scheduler = ddim
    A = cfg.action_feature.shape[0]
    gen = torch.Generator().manual_seed(a.seed)

    def cond(idx_list):
        items = [ds[j] for j in idx_list]
        raw = {k: torch.stack([it[k] for it in items]) for k in items[0] if torch.is_tensor(items[0][k])}
        raw["task"] = [it.get("task", "") for it in items]
        b = pre(raw)
        imgs = torch.stack([b[k] for k in cfg.image_features], dim=-4)
        return model._prepare_global_conditioning({OBS_STATE: b[OBS_STATE], OBS_IMAGES: imgs}), raw

    @torch.no_grad()
    def sample(gc, noise, k):
        model.num_inference_steps = k
        out = model.conditional_sample(noise.shape[0], global_cond=gc, noise=noise)
        return post(out[:, start:]).detach().float().cpu()  # (B, H-start, A) dataset units

    recs, t0 = [], time.time()
    for bi in range(0, len(rows), a.batch_size):
        if a.max_batches and bi // a.batch_size >= a.max_batches:
            break
        idx = rows[bi:bi + a.batch_size]
        B = len(idx)
        noise = torch.randn(B, H, A, generator=gen).to(dev)
        with torch.no_grad():
            gc0, raw0 = cond(idx)
            truth = raw0[ACTION][:, start:].float()
            preds = {k: sample(gc0, noise, k) for k in a.ks + [a.ref_k]}
            refs = {}
            for d in a.delays:
                refs[d] = preds[a.ref_k] if d == 0 else sample(cond([j + d for j in idx])[0], noise, a.ref_k)
        for j in range(B):
            e, f = int(ep[idx[j]]), int(fr[idx[j]])
            for k, pr in preds.items():
                for d in a.delays:
                    for ta in a.tas:
                        x = pr[j, d:d + ta]
                        rec = dict(episode=e, frame=f, phase=phase_of[(e, f)], k=k, d=d, ta=ta,
                                   e_joint=((x - refs[d][j, :ta]).abs() / act_std).mean().item(),
                                   e_gt=((x - truth[j, d:d + ta]).abs() / act_std).mean().item())
                        recs.append(rec)
        print(f"{min(bi + B, len(rows))}/{len(rows)} frames  {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fdf = pd.DataFrame(recs)
    fdf.to_csv(out.with_name(out.stem + "_frames.csv"), index=False)
    g = fdf.groupby(["phase", "k", "d", "ta"])[["e_joint", "e_gt"]].mean()
    allp = fdf.groupby(["k", "d", "ta"])[["e_joint", "e_gt"]].mean().assign(phase="all")
    summ = pd.concat([g.reset_index(), allp.reset_index()])
    summ["n"] = summ.apply(lambda r: int(((fdf.k == r.k) & (fdf.d == r.d) & (fdf.ta == r.ta)
                                          & ((fdf.phase == r.phase) | (r.phase == "all"))).sum()), axis=1)
    summ.round(5).to_csv(out, index=False)
    print("\njoint error vs fresh policy (normalized MAE), T_a=16; rows K, cols d")
    for ph in PHASES + ["all"]:
        t = summ[(summ.phase == ph) & (summ.ta == 16)].pivot(index="k", columns="d", values="e_joint")
        if len(t):
            print(f"\n[{ph}]\n{t.round(4).to_string()}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
