"""Does the policy correct its own drift, or amplify it? (compounding error, measured offline)

Why this exists. stale_sweep.py is teacher-forced: at every frame it hands the policy the
RECORDED observation and compares the predicted chunk to the RECORDED action. The policy is
re-anchored to the human's trajectory every tick and never sees a state it reached by its own
mistake. So teacher-forced error cannot observe compounding, by construction -- and compounding
is what the arm trials say is killing us: 7 of 20 trials arrived over the slot and never
committed, with the policy's actions at `insert` simultaneously the closest to the
demonstration of any phase and the most peaked. Accurate per tick, wrong in aggregate.

What is measured. Perturb the observed state by delta, keep everything else identical
(including the starting noise), and ask how much the commanded action moves:

    g = mean|a(s+delta) - a(s)| / mean|delta|        (both normalized by the action std)

The threshold is principled because this policy's action IS an absolute joint position
(so_follower.py writes it straight to Goal_Position):

    g = 0   the same absolute target is commanded wherever the arm is -> drift erased in
            one step. Fully corrective.
    g = 1   the target shifts by exactly the drift -> drift persists unchanged. Neutral.
    g > 1   drift grows. This is compounding, and it is what a teacher-forced metric hides.

delta defaults to 0.15 action standard deviations, which is the policy's own measured held-out
error (results/stale_sweep_v2_heldout.csv). So the question asked is the one that matters: if
the policy is off by the amount it is typically off by, does that error shrink or grow?

LIMITATION, and it decides how to read the output. Only the state is perturbed; the images
stay on the human's trajectory, because rendering a camera view from a pose the human never
visited needs a simulator. Nominal images are themselves a corrective signal -- they tell the
policy it is on track -- so this UNDERSTATES drift propagation and g is a lower bound. g > 1
is therefore a strong result; g < 1 is weak evidence, since vision was helping.

Run (Mac, MPS):
  python analysis/drift_gain.py --policy loopwatt/slot_v2_diffusion_h64-ema \
      --dataset loopwatt/loopwatt_slot_v2_heldout --episodes 0 1 2 3 4 \
      --release-margin 6 --out results/drift_gain_v2_heldout.csv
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
from k_sweep import GRIPPER, label_phases, make_scheduler  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="loopwatt/slot_v2_diffusion_h64-ema")
    p.add_argument("--dataset", default="loopwatt/loopwatt_slot_v2_heldout")
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--ks", type=int, nargs="+", default=[4, 16])
    p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 3, 6, 8])
    p.add_argument("--tas", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--delta-sds", type=float, nargs="+", default=[0.15],
                   help="perturbation size in action std units; pass several to test linearity")
    p.add_argument("--n-dirs", type=int, default=4, help="random perturbation directions per frame")
    p.add_argument("--joints", choices=["arm", "all"], default="arm",
                   help="arm perturbs the 5 arm joints only; drift in the gripper is not the failure")
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    p.add_argument("--out", default="results/drift_gain_v2_heldout.csv")
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--release-margin", type=float, default=None)
    a = p.parse_args()
    dev = torch.device(a.device)

    cfg = PreTrainedConfig.from_pretrained(a.policy)
    cfg.device = a.device
    policy = DiffusionPolicy.from_pretrained(a.policy, config=cfg).to(dev).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=a.policy,
        preprocessor_overrides={"device_processor": {"device": a.device}})
    H, start = cfg.horizon, cfg.n_obs_steps - 1
    dmax, tamax = max(a.delays), max(a.tas)
    assert dmax + tamax <= H - start, f"d+T_a={dmax + tamax} exceeds usable horizon {H - start}"

    meta = LeRobotDatasetMetadata(a.dataset)
    ds = LeRobotDataset(a.dataset, episodes=a.episodes,
                        delta_timestamps=resolve_delta_timestamps(cfg, meta))
    df = ds.hf_dataset.select_columns(["episode_index", "frame_index", OBS_STATE]).to_pandas()
    ep = df["episode_index"].to_numpy().astype(int)
    fr = df["frame_index"].to_numpy().astype(int)
    st = np.stack([np.asarray(s, dtype=np.float32) for s in df[OBS_STATE]])
    phase_of, last_frame = {}, {}
    for e in a.episodes:
        m = ep == e
        o = np.argsort(fr[m])
        last_frame[e] = int(fr[m].max())
        for f, lab in zip(fr[m][o],
                          label_phases(st[m][o], meta.fps, release_margin=a.release_margin),
                          strict=True):
            phase_of[(e, int(f))] = lab
    rows = [i for i in range(len(ds))
            if fr[i] % a.stride == 0 and fr[i] + dmax + tamax <= last_frame[ep[i]]]

    act_std = torch.as_tensor(meta.stats[ACTION]["std"], dtype=torch.float32)
    A = cfg.action_feature.shape[0]
    model = policy.diffusion
    model.noise_scheduler = make_scheduler(cfg, "DDIM")
    gen = torch.Generator().manual_seed(a.seed)
    dir_gen = torch.Generator().manual_seed(a.seed + 1)
    live = slice(0, GRIPPER) if a.joints == "arm" else slice(0, A)

    def build_raw(idx_list):
        items = [ds[j] for j in idx_list]
        raw = {k: torch.stack([it[k] for it in items])
               for k in items[0] if torch.is_tensor(items[0][k])}
        raw["task"] = [it.get("task", "") for it in items]
        return raw

    def gc_from(raw, delta=None):
        # Clone the state before handing it to the preprocessor: the pipeline is free to
        # normalize in place, and the unperturbed baseline must stay untouched.
        r = dict(raw)
        s = raw[OBS_STATE].clone()
        if delta is not None:
            s = s + delta
        r[OBS_STATE] = s
        b = pre(r)
        imgs = torch.stack([b[k] for k in cfg.image_features], dim=-4)
        return model._prepare_global_conditioning({OBS_STATE: b[OBS_STATE], OBS_IMAGES: imgs})

    @torch.no_grad()
    def sample(gc, noise, k):
        model.num_inference_steps = k
        out = model.conditional_sample(noise.shape[0], global_cond=gc, noise=noise)
        return post(out[:, start:]).detach().float().cpu()

    recs, t0 = [], time.time()
    for bi in range(0, len(rows), a.batch_size):
        if a.max_batches and bi // a.batch_size >= a.max_batches:
            break
        idx = rows[bi:bi + a.batch_size]
        B = len(idx)
        noise = torch.randn(B, H, A, generator=gen).to(dev)
        raw = build_raw(idx)
        with torch.no_grad():
            gc0 = gc_from(raw)
            base = {k: sample(gc0, noise, k) for k in a.ks}

        for scale in a.delta_sds:
            for di in range(a.n_dirs):
                # One direction per sample, shared across both observation steps: a drifted arm
                # carries the same offset in its recent history, not a fresh one each frame.
                u = torch.randn(B, 1, A, generator=dir_gen)
                u[..., live.stop:] = 0.0
                u = u / u[..., live].abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
                delta = u * scale * act_std            # dataset units (degrees)
                dnorm = (delta[..., live].abs() / act_std[live]).mean().item()
                with torch.no_grad():
                    gcp = gc_from(raw, delta)
                    pert = {k: sample(gcp, noise, k) for k in a.ks}
                for j in range(B):
                    e, f = int(ep[idx[j]]), int(fr[idx[j]])
                    for k in a.ks:
                        diff = ((pert[k][j] - base[k][j]).abs() / act_std)
                        for d in a.delays:
                            for ta in a.tas:
                                recs.append(dict(
                                    episode=e, frame=f, phase=phase_of[(e, f)], k=k, d=d, ta=ta,
                                    scale=scale, dir=di,
                                    g_first=diff[d, live].mean().item() / dnorm,
                                    g_chunk=diff[d:d + ta, live].mean().item() / dnorm,
                                ))
        print(f"{min(bi + B, len(rows))}/{len(rows)} frames  {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fdf = pd.DataFrame(recs)
    fdf.to_csv(out.with_name(out.stem + "_frames.csv"), index=False)
    agg = (fdf.groupby(["phase", "k", "d", "ta", "scale"])
              .agg(g_first=("g_first", "mean"), g_chunk=("g_chunk", "mean"),
                   g_chunk_sd=("g_chunk", "std"), n=("g_chunk", "size"))
              .reset_index())
    allp = (fdf.groupby(["k", "d", "ta", "scale"])
               .agg(g_first=("g_first", "mean"), g_chunk=("g_chunk", "mean"),
                    g_chunk_sd=("g_chunk", "std"), n=("g_chunk", "size"))
               .reset_index().assign(phase="all"))
    pd.concat([agg, allp], ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out} and {out.with_name(out.stem + '_frames.csv')}")


if __name__ == "__main__":
    main()
