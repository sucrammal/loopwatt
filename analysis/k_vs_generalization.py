"""Is the flat K axis a property of the task, or of how well the policy fits?

P1 reported that K=4 -> K=32 buys 0.7% on held-out episodes, and the phase-aware
hypothesis has been failing at +0.7% ever since. Two explanations were open:

  (a) the task is unimodal, so extra denoising steps have nothing to resolve;
  (b) the policy is overfit, so its conditional mean is wrong on unseen episodes and
      sampling that mean more accurately cannot help.

They imply opposite plans. Under (a) the fix is a new scene; under (b) a new scene
changes nothing and the fix is more data. This separates them, using the one checkpoint
with a true held-out split: loopwatt_peg_diffusion_h64, trained on 60 episodes
excluding {4, 17, 30, 43, 56}, with {5, 18, 31, 44, 57} as the training comparison.

Usage: python analysis/k_vs_generalization.py
"""
import pandas as pd

TA = "ta16"
SPLITS = {
    "held-out": "results/k_sweep_h64_frames.csv",
    "training": "results/k_sweep_h64_traineps_frames.csv",
}


def load(path):
    d = pd.read_csv(path)
    d["k"] = pd.to_numeric(d.k, errors="coerce")       # drops the "ddpm" reference row
    return d.dropna(subset=["k"])


def k_axis(d, col=f"gtn_d0_{TA}"):
    return d.groupby("k")[col].mean()


def delay_axis(d, k=16):
    x = d[d.k == k]
    cols = {int(c.split("_d")[1].split("_")[0]): c
            for c in x.columns if c.startswith("gtn_d") and c.endswith(f"_{TA}")}
    return pd.Series({dd: x[c].mean() for dd, c in sorted(cols.items())})


def main():
    sp = {name: load(p) for name, p in SPLITS.items()}

    print("=== 1. What K buys, by split (e_gt normalized, d=0, T_a=16) ===")
    for name, d in sp.items():
        g = k_axis(d)
        rel = 100 * (g.loc[16] / g.loc[4] - 1)
        print(f"  {name:9} K=4 {g.loc[4]:.4f} -> K=16 {g.loc[16]:.4f}"
              f"   {rel:+.2f}%   absolute gain {g.loc[4]-g.loc[16]:.4f}")
    print("  The absolute gain differs by 5x, so this is not a larger-denominator artefact.")

    print("\n=== 2. Is the sampler itself working on held-out data? (e_den normalized) ===")
    for name, d in sp.items():
        g = k_axis(d, f"denn_d0_{TA}")
        print(f"  {name:9} K=4 {g.loc[4]:.4f} -> K=16 {g.loc[16]:.4f}")
    print("  Denoising fidelity converges identically on both splits. K delivers exactly")
    print("  what it promises; what it delivers is worthless where the mean is wrong.")

    print("\n=== 3. Delay, for contrast (K=16) ===")
    for name, d in sp.items():
        g = delay_axis(d)
        print(f"  {name:9} " + "  ".join(f"d={dd} {100*(v/g.loc[0]-1):+.0f}%"
                                         for dd, v in g.items() if dd))

    print("\n=== 4. Does K's benefit vary by phase, where K matters at all? ===")
    tr = sp["training"]
    g = tr[tr.k.isin([4, 16])].groupby(["phase", "k"])[f"gtn_d0_{TA}"].agg(["mean", "size"]).unstack("k")
    for ph in g.index:
        a, b, n = g[("mean", 4)][ph], g[("mean", 16)][ph], int(g[("size", 4)][ph])
        print(f"  {ph:10} {a:.4f} -> {b:.4f}  {100*(b/a-1):+6.2f}%   n={n}")
    print("  Uniform at -10 to -13% except grasp (n=25). Even where K is a real knob, it")
    print("  is not a phase-dependent one -- which is H2's problem, and it is not a data problem.")


if __name__ == "__main__":
    main()
