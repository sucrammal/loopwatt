"""Re-label phases on an existing k_sweep run and re-aggregate, without re-sampling.

  python analysis/phase_split.py --frames results/k_sweep_frames.csv --out results/k_sweep_by_phase.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from k_sweep import PHASES, label_phases  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="loopwatt/loopwatt_peg_clean")
p.add_argument("--frames", default="results/k_sweep_frames.csv")
p.add_argument("--out", default="results/k_sweep_by_phase.csv")
a = p.parse_args()

fr = pd.read_csv(a.frames)
eps = sorted(fr.episode.unique().tolist())
ds = LeRobotDataset(a.dataset, episodes=eps)
df = ds.hf_dataset.select_columns(["episode_index", "frame_index", "observation.state"]).to_pandas()
lab = {}
for e in eps:
    d = df[df.episode_index == e].sort_values("frame_index")
    for f, l in zip(d.frame_index, label_phases(np.stack(d["observation.state"].values), ds.meta.fps)):
        lab[(e, int(f))] = l
fr["phase"] = [lab[(e, int(f))] for e, f in zip(fr.episode, fr.frame)]
metrics = [c for c in fr.columns if c[:3] in ("gt_", "gtn", "den")]
g = fr.groupby(["k", "phase"])[metrics].mean()
allp = fr.groupby("k")[metrics].mean().assign(phase="all").set_index("phase", append=True)
out = pd.concat([g, allp]).reset_index()
out["n"] = out.apply(lambda r: int(((fr.k == r.k) & ((fr.phase == r.phase) | (r.phase == "all"))).sum()), axis=1)
out.round(4).to_csv(a.out, index=False)

order = [str(k) for k in ["4", "8", "16", "32", "100", "ddpm"]]
print("frames per phase:", fr[fr.k == fr.k.iloc[0]].phase.value_counts().to_dict())
for m, name in [("gtn_d0_ta16", "error vs demo (normalized MAE, d=0, T_a=16)"),
                ("denn_d0_ta16", "denoising error vs DDIM-100"),
                ("gtn_d5_ta16", "error vs demo at delay d=5")]:
    t = out.pivot(index="k", columns="phase", values=m)
    t.index = t.index.astype(str)
    t = t.reindex([k for k in order if k in t.index])[[c for c in PHASES + ["all"] if c in t.columns]]
    print(f"\n{name}\n{t.round(4).to_string()}")
print(f"\nwrote {a.out}")
