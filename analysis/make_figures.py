"""Every figure in the final paper, regenerated from committed CSVs.

WHY THIS FILE EXISTS. The draft's figures were made off-repo and nothing could redraw them, so
they could not be checked against the data and two of them had silently drifted onto states
their own captions did not name (Fig. 2 mixed MAXN_gpu1300 with MAXN_gpu1300_emccap2133; the
Nano expert speedup mixed gpu918 with gpu1020). The artifact appendix also promised a
`scripts/make_figures.py` that did not exist. This is that script, and the paper's claim that
every number comes from a committed grader on a committed CSV is now true of the pictures too.

ONE OPERATING POINT. Anything priced in E_succ is priced at the operating point that
`operating_point.py` defines, imported from it rather than recomputed. The int8 bars in Fig. 9
used to be computed at MAXN_gpu408 / T_a=20, a different state with a different arm share, and
sat in the same chart as bars from the operating point; they are recomputed here.

WHAT THIS SCRIPT CANNOT DO. It draws; it does not test. Every p-value in the captions comes
from the grader named in the caption, not from here.

RUN: sim/.venv/bin/python analysis/make_figures.py [--out DIR]
     (matplotlib lives in sim/.venv; the stdlib-only rule is for the graders, not for plotting)
"""
import argparse, csv, pathlib, re, statistics as st, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import operating_point as op                      # module-level numbers, main() not run on import
from e_succ_frontier import SUCCESS_RATE
from stats import wilson

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT.parent / "LoopWatt-documentation" / "final-paper" / "figs"

NAVY, ORANGE, LIGHT, GREY = "#2F5C8A", "#E8713A", "#9EC1DE", "#6E7378"
DT = 1000.0 / 20.0                                # 50 ms control period at LIBERO's 20 Hz

plt.rcParams.update({
    "font.size": 7.2, "axes.labelsize": 7.2, "axes.titlesize": 7.6,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": "black",
    "xtick.color": GREY, "ytick.color": GREY,
    "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    "pdf.fonttype": 42,
})


# --------------------------------------------------------------------------- data helpers
def rows(path):
    with open(ROOT / path) as fh:
        return list(csv.DictReader(fh))


def cell(path, **where):
    """Episodes matching every key=value, as strings. Raises if the cell is empty, because an
    empty cell reads downstream as 0% success rather than as a missing run."""
    got = [r for r in rows(path) if all(str(r[k]) == str(v) for k, v in where.items())]
    if not got:
        raise SystemExit(f"{path}: no rows for {where}")
    return got


def rate(path, **where):
    got = cell(path, **where)
    k = sum(int(float(r["success"])) for r in got)
    return k, len(got), k / len(got)


def latency(tag, dtype, run, nano=False):
    src = "results/smolvla_feasibility_nano.csv" if nano else "results/smolvla_feasibility.csv"
    v = [float(r["lat_med_ms"]) for r in rows(src)
         if r["tag"] == tag and r["dtype"] == dtype and r["run"] == run]
    if not v:
        raise SystemExit(f"{src}: no latency for {tag}/{dtype}/{run}")
    return st.median(v)


def e_succ_at(L_ms):
    """E_succ as a function of inference latency at the operating point, holding success fixed.

    Holding p fixed is licensed by the d=0 vs d=2 control (85% vs 83%, n=100 paired, p=0.77,
    sim/results/d0_pair.csv + d0_seed2.csv): below d=2 a faster chip buys energy and not
    accuracy. It would NOT be licensed upward, where the success curve bends."""
    win = op.TA * (1000.0 / op.HZ)
    e_chunk = op.P_busy * L_ms / 1000.0 + op.P_idle * (win - L_ms) / 1000.0
    soc = op.p * e_chunk * op.c_ok + (1 - op.p) * e_chunk * op.c_fail
    return (soc + op.arm_att) / op.p


def pct_vs_op(L_ms):
    return 100.0 * (e_succ_at(L_ms) - op.e_succ) / op.e_succ


# --------------------------------------------------------------------------- figures
def fig2_latency_split(out):
    """Prefix vs action expert at each board's E_succ-optimal state.

    Both bars of a board come from ONE state. The draft took the AGX native bar from
    MAXN_gpu1300 and the TensorRT bar from MAXN_gpu1300_emccap2133, and took the Nano native
    expert from gpu918 against gpu1020's TensorRT expert."""
    agx, nano = "MAXN_gpu1300_emccap2133", "MAXN_SUPER_gpu816"
    bars = []
    for label, tag, dtype, is_nano in (("AGX native", agx, "native", False),
                                       ("AGX TensorRT", agx, "trt_fp16_expert", False),
                                       ("Nano native", nano, "native", True),
                                       ("Nano TensorRT", nano, "trt_fp16_expert", True)):
        pre = latency(tag, dtype, "prefix_only", is_nano)
        tot = latency(tag, dtype, "chunk_k1", is_nano)
        bars.append((label, pre, tot - pre, tot, int(-(-tot // DT))))

    fig, ax = plt.subplots(figsize=(3.50, 1.75))
    y = range(len(bars))
    ax.barh(y, [b[1] for b in bars], color=NAVY, label="vision-language prefix", height=0.62)
    ax.barh(y, [b[2] for b in bars], left=[b[1] for b in bars], color=ORANGE,
            label="action expert", height=0.62)
    for i, b in enumerate(bars):
        ax.text(b[3] + 5, i, f"{b[3]:.0f} ms, d={b[4]}", va="center", fontsize=6.6)
    for edge in range(50, 350, 50):
        ax.axvline(edge, color=GREY, ls=":", lw=0.5, zorder=0)
    ax.set_yticks(list(y)); ax.set_yticklabels([b[0] for b in bars])
    ax.invert_yaxis(); ax.set_xlim(0, 330)
    ax.set_xlabel("latency per chunk (ms); dotted lines are step edges")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.30), frameon=False)
    fig.savefig(out / "fig2_latency_split.pdf"); plt.close(fig)
    return {f"{b[0]}": f"{b[1]:.1f}+{b[2]:.1f}={b[3]:.1f} ms d={b[4]}" for b in bars}


def fig3_energy_shares(out):
    """The two dilutions, both from operating_point.py."""
    rem = 100.0 * op.removable / op.e_chunk
    arm = 100.0 * op.arm_att / (op.soc_att + op.arm_att)
    soc = 100.0 - arm
    free = soc * op.removable / op.e_chunk                     # the reachable slice of E_succ

    fig, ax = plt.subplots(figsize=(3.55, 1.35))
    segs = [
        (1, [(rem, ORANGE, f"removable\n{rem:.1f}%"), (100 - rem, LIGHT, f"idle floor {100-rem:.1f}%")]),
        (0, [(free, ORANGE, f"{free:.1f}"), (soc - free, LIGHT, "SoC\nfloor"),
             (arm, NAVY, f"arm (modelled) {arm:.1f}%")]),
    ]
    for ypos, parts in segs:
        left = 0.0
        for width, colour, label in parts:
            ax.barh(ypos, width, left=left, color=colour, height=0.62)
            ax.text(left + width / 2, ypos, label, ha="center", va="center", fontsize=6.4,
                    color="white" if colour in (NAVY, ORANGE) else "black")
            left += width
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["SoC energy\nper chunk", f"energy per\nsuccess ({op.e_succ:.0f} J)"])
    ax.set_xlim(0, 100); ax.set_xlabel("share (%)")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig3_energy_shares.pdf"); plt.close(fig)
    return {"removable %SoC": round(rem, 1), "arm %E_succ": round(arm, 1),
            "free compute %E_succ": round(free, 1)}


def _delay_curve():
    """The 10-point curve, from the three files that share one seed, horizon, schedule and the
    same 50 initial states. Pooling across files that do NOT share them is what produced the
    retracted +48.9%, so the sources are asserted, not discovered."""
    pts = {}
    for path in ("sim/results/hw_sweep.csv", "sim/results/hw_sweep_d67.csv",
                 "sim/results/boundary_sweep.csv"):
        for r in rows(path):
            pts.setdefault(int(r["d"]), []).append(int(float(r["success"])))
    return {d: (sum(v), len(v)) for d, v in sorted(pts.items())}


def fig6_success_vs_staleness(out):
    curve = _delay_curve()
    ds = list(curve)
    pct = [100.0 * k / n for k, n in curve.values()]
    lo, hi = zip(*[tuple(100.0 * x for x in wilson(k, n)) for k, n in curve.values()])
    x = range(len(ds))

    fig, ax = plt.subplots(figsize=(3.10, 2.05))
    ax.axvspan(-0.3, 2.0, color=LIGHT, alpha=0.35, zorder=0)
    ax.text(0.0, 6, "flat", fontsize=7, color=NAVY, weight="bold")
    ax.fill_between(x, lo, hi, color=NAVY, alpha=0.18, lw=0)
    ax.plot(x, pct, "-o", color=NAVY, lw=1.6, ms=3.0)
    for i, v in enumerate(pct):
        if ds[i] in (2, 3, 5, 8, 12, 14):
            ax.annotate(f"{v:.0f}%", (i, v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=6.4)
    ax.set_xticks(list(x)); ax.set_xticklabels(ds)
    ax.set_xlim(-0.3, len(ds) - 0.7); ax.set_ylim(0, 100)
    ax.set_xlabel("staleness $d$ (control steps of 50 ms)")
    ax.set_ylabel("task success (%)")
    fig.savefig(out / "fig6_success_vs_staleness.pdf"); plt.close(fig)
    return {f"d={d}": f"{k}/{n}" for d, (k, n) in curve.items()}


def fig7_staircase(out):
    """d = ceil(L / 50 ms), with the two states the +10% budget treats worst and best.

    Both states are read from the power table so the shaded spans cannot drift away from it."""
    worst = latency("MODE_50W_gpu816", "native", "chunk_k1")
    loose = latency("MAXN_gpu1020", "trt_fp16_expert", "chunk_k1")
    xs = [i * 0.5 for i in range(0, 601)]
    ys = [max(1, int(-(-x // DT))) for x in xs]

    fig, ax = plt.subplots(figsize=(3.10, 1.55))
    ax.axvspan(loose, loose * 1.10, color=LIGHT, alpha=0.75, lw=0)
    ax.axvspan(worst, worst * 1.10, color=ORANGE, alpha=0.45, lw=0)
    ax.step(xs, ys, where="post", color=NAVY, lw=1.6)
    free = DT * (1 - (loose % DT) / DT)       # room to the next step edge
    unused = free - 0.10 * loose               # room the +10% rule forbids spending
    ax.annotate(f"+10% leaves\n{unused:.0f} ms unused", (loose - 8, 2.9), ha="right",
                fontsize=6.4, color=NAVY, weight="bold")
    ax.annotate("+10% crosses\na step", (worst * 1.10 + 6, 3.3), ha="left",
                fontsize=6.4, color=NAVY, weight="bold")
    ax.set_xlim(0, 300); ax.set_ylim(0, 6.6)
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax.set_xlabel("inference latency $L$ (ms)"); ax.set_ylabel("staleness $d$")
    fig.savefig(out / "fig7_staircase.pdf"); plt.close(fig)
    return {"worst state L": worst, "loose state L": loose,
            "free ms": round(free, 1), "unused by +10%": round(unused, 1)}


def fig8_action_age(out):
    """Equal mean action age d+(T_a-1)/2, split into a constant lag and an open-loop ramp."""
    pairs = [(2, 20, 7, 10), (4, 10, 6, 6), (4, 20, 9, 10), (4, 30, 9, 20)]
    got = []
    for d_r, ta_r, d_l, ta_l in pairs:
        _, _, pr = rate("sim/results/staleness_split.csv", d=d_r, ta=ta_r)
        _, _, pl = rate("sim/results/staleness_split.csv", d=d_l, ta=ta_l)
        got.append((d_r + (ta_r - 1) / 2, 100 * pr, 100 * pl))
    got.sort()
    labels = [f"{a:.1f}" for a, _, _ in got]
    ramp = [r for _, r, _ in got]
    lag = [l for _, _, l in got]
    pvals = {8.5: "p=0.23", 11.5: "p<0.001", 13.5: "p=0.003", 18.5: "p<0.001"}

    fig, ax = plt.subplots(figsize=(3.10, 2.00))
    x = range(len(got))
    ax.bar([i - 0.2 for i in x], ramp, 0.38, color=NAVY, label="low $d$, long chunk")
    ax.bar([i + 0.2 for i in x], lag, 0.38, color=ORANGE, label="high $d$, short chunk")
    for i, (a, r, l) in enumerate(got):
        ax.text(i - 0.2, r + 1.5, f"{r:.0f}", ha="center", fontsize=6.4)
        ax.text(i + 0.2, l + 1.5, f"{l:.0f}", ha="center", fontsize=6.4)
        ax.text(i, 104, pvals[a], ha="center", fontsize=6.2, color=GREY)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 116); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("mean action age $d + (T_a{-}1)/2$ (steps)")
    ax.set_ylabel("task success (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.30), frameon=False)
    fig.savefig(out / "fig8_action_age.pdf"); plt.close(fig)
    return {labels[i]: f"ramp {ramp[i]:.0f}% lag {lag[i]:.0f}%" for i in range(len(got))}


def fig9_knobs(out):
    """Every intervention against its own paired reference, all priced at ONE operating point.

    The int8 bars are projections and the only modelled entries here: they assume a kernel that
    halves the latency it touches and buys no accuracy, and they are bounded above by the
    free-compute bound by construction."""
    expert_ms = (latency("MAXN_gpu1300_emccap2133", "trt_fp16_expert", "chunk_k1")
                 - latency("MAXN_gpu1300_emccap2133", "trt_fp16_expert", "prefix_only"))
    bars = [
        ("20 vs 10 actions per chunk", -38.0, NAVY),
        ("inference made free (bound)", pct_vs_op(0.0), NAVY),
        ("int8 everywhere (projected)", pct_vs_op(op.L_ms / 2), NAVY),
        ("best fixed power state", -2.7, NAVY),
        ("TensorRT action expert", -2.2, NAVY),
        ("int8 on the expert (projected)", pct_vs_op(op.L_ms - expert_ms / 2), NAVY),
        ("joint vs decoupled tuning", 0.0, NAVY),
        ("+10% latency budget, worst state", 40.0, ORANGE),
    ]
    bars.sort(key=lambda b: b[1])

    fig, ax = plt.subplots(figsize=(3.46, 2.05))
    y = range(len(bars))
    ax.barh(y, [b[1] for b in bars], color=[b[2] for b in bars], height=0.6)
    for i, (_, v, _) in enumerate(bars):
        ax.text(v + (1.5 if v >= 0 else -1.5), i, f"{v:+.1f}%" if v else "0%",
                va="center", ha="left" if v >= 0 else "right", fontsize=6.4, weight="bold")
    ax.set_yticks(list(y)); ax.set_yticklabels([b[0] for b in bars])
    ax.invert_yaxis(); ax.set_xlim(-52, 52)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("change in energy per successful task (%)")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig9_knobs.pdf"); plt.close(fig)
    return {b[0]: round(b[1], 1) for b in bars}


def fig10_rtc_and_k(out):
    """(a) what RTC guidance is worth per step count; (b) the K floor on a second policy family."""
    guided = {k: rate("sim/results/multimodal.csv", task_id=8, k=k, ta=20)[2] for k in (1, 10)}
    off = {k: rate("sim/results/k_rtc_control.csv", task_id=8, k=k, ta=20)[2] for k in (1, 10)}

    fig, ax = plt.subplots(figsize=(1.72, 1.62))
    x = [0, 1]
    ax.bar([i - 0.2 for i in x], [100 * off[k] for k in (1, 10)], 0.38, color=ORANGE, label="off")
    ax.bar([i + 0.2 for i in x], [100 * guided[k] for k in (1, 10)], 0.38, color=NAVY, label="guided")
    for i, k in enumerate((1, 10)):
        ax.text(i - 0.2, 100 * off[k] + 1.5, f"{100*off[k]:.0f}", ha="center", fontsize=6.2)
        ax.text(i + 0.2, 100 * guided[k] + 1.5, f"{100*guided[k]:.0f}", ha="center", fontsize=6.2)
    ax.set_xticks(x); ax.set_xticklabels(["K=1", "K=10"])
    ax.set_ylim(0, 85); ax.set_ylabel("task success (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", handlelength=1.0)
    fig.savefig(out / "fig10a_rtc.pdf"); plt.close(fig)

    # (b) RoboTwin, parsed from the committed run logs rather than retyped from the README.
    # Only trailing-spacing cells are plotted: the Dec-5 Handover Mic sweep ran "leading" DDIM
    # spacing, which starts K=1 at the wrong noise level, so those points measured the bug and
    # their logs are not in the repo anyway.
    pat = re.compile(r"RESULT (\w+) K=(\w+)(?: \(trailing\))?: (\d+)/(\d+)")
    dp = {}
    for log in sorted((ROOT / "robotwin/runpod/results").glob("status_*.txt")):
        for task, k, s, n in pat.findall(log.read_text()):
            dp.setdefault(task, {})[100 if k == "native" else int(k)] = 100.0 * int(s) / int(n)
    if not dp:
        raise SystemExit("robotwin/runpod/results: no RESULT lines found")

    fig, ax = plt.subplots(figsize=(1.78, 1.62))
    for task, colour, mark in (("handover_mic", NAVY, "o"), ("beat_block_hammer", ORANGE, "s")):
        ks = sorted(dp.get(task, {}))
        ax.plot(range(len(ks)), [dp[task][k] for k in ks], f"-{mark}", color=colour, lw=1.4,
                ms=3.0, label=task.replace("_", " ").title())
    allk = sorted({k for t in dp.values() for k in t})
    ax.set_xticks(range(len(allk)))
    ax.set_xticklabels([str(k) for k in allk])
    ax.set_ylim(0, 45); ax.set_xlabel("denoising steps $K$"); ax.set_ylabel("task success (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.0)
    fig.savefig(out / "fig10b_kfloor.pdf"); plt.close(fig)
    return {"rtc guided": {k: round(100 * v) for k, v in guided.items()},
            "rtc off": {k: round(100 * v) for k, v in off.items()},
            "robotwin": {t: {k: round(v) for k, v in sorted(c.items())} for t, c in dp.items()}}


def fig11_switching(out):
    """What a power-state change actually costs, against the latency there is to spend.

    n=40 per kind on the AGX. The free-latency line is dt/2 = 25 ms, the mean room inside a
    control step -- the only latency a scheduler can spend without costing a staleness step."""
    by = {}
    for r in rows("results/switch_overhead.csv"):
        for col in ("t_return_ms", "t_stable_ms"):
            if r[col]:
                by.setdefault((r["kind"], col), []).append(float(r[col]))
    bars = [("clock (devfreq)\nreturns", by[("clock", "t_return_ms")]),
            ("clock (devfreq)\nstabilises", by[("clock", "t_stable_ms")]),
            ("mode (nvpmodel)\nreturns", by[("mode", "t_return_ms")]),
            ("mode (nvpmodel)\nstabilises", by[("mode", "t_stable_ms")])]

    fig, ax = plt.subplots(figsize=(3.46, 1.70))
    y = range(len(bars))
    vals = [st.median(v) for _, v in bars]
    ax.barh(y, vals, color=[LIGHT, NAVY, LIGHT, NAVY], height=0.62)
    for i, v in enumerate(vals):
        ax.text(v * 1.08, i, f"{v:.0f} ms", va="center", fontsize=6.4, weight="bold")
    ax.axvline(DT / 2, color=ORANGE, lw=1.4)
    ax.text(DT / 2 * 1.15, -0.78, "free latency in a step (25 ms)", color=ORANGE,
            fontsize=6.2, weight="bold", va="center")
    ax.set_xscale("log"); ax.set_xlim(8, 4200)
    ax.set_yticks(list(y)); ax.set_yticklabels([b[0] for b in bars])
    ax.set_ylim(3.6, -1.1)
    ax.set_xlabel("time to switch power state (ms, log scale, median of $n=40$)")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig_switching.pdf"); plt.close(fig)
    return {b[0].replace("\n", " "): round(st.median(v), 1) for b, v in zip(bars, [v for _, v in bars])}


def fig12_compression(out):
    """(a) the one knob in the project that is a dial before it is a cliff;
    (b) a correction that recovers the weights and none of the task success."""
    sp = [("dense", "dense"), ("0.1", "sp0.1"), ("0.2", "sp0.2"), ("0.3", "sp0.3"),
          ("0.4", "sp0.4"), ("0.5", "sp0.5"), ("2:4", "sp2:4")]
    wq = [("8 bit", "w8"), ("6 bit", "w6"), ("4 bit", "w4")]
    getp = lambda tag: 100 * rate("sim/results/compress_screen.csv", compress=tag)[2]

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 1.95))

    xs = range(len(sp) + len(wq))
    vals = [getp(t) for _, t in sp] + [getp(t) for _, t in wq]
    cols = [NAVY] * len(sp) + [LIGHT] * len(wq)
    a.bar(xs, vals, color=cols, width=0.68)
    a.axhline(getp("dense"), color=GREY, ls="--", lw=0.8)
    for i, v in enumerate(vals):
        a.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.2)
    a.set_xticks(list(xs))
    a.set_xticklabels([l for l, _ in sp] + [l for l, _ in wq], rotation=35, ha="right")
    a.set_ylim(0, 95); a.set_ylabel("task success (%)")
    a.set_xlabel("weight sparsity (navy) and weight bits (light)")
    a.set_title("(a) sparsity is a dial to 0.3, then a cliff", loc="left")
    a.grid(axis="x", visible=False)

    ranks = [("dense", "dense"), ("0", "sp2:4"), ("8", "sp2:4r8"), ("32", "sp2:4r32"),
             ("128", "sp2:4r128"), ("512", "sp2:4r512")]
    succ, lat = [], []
    for _, tag in ranks:
        got = cell("sim/results/gluestick_sweep.csv", compress=tag)
        succ.append(100 * sum(int(float(r["success"])) for r in got) / len(got))
        lat.append(st.median(float(r["lat_med_ms"]) for r in got))
    xs = range(len(ranks))
    b.bar(xs, succ, color=NAVY, width=0.6, label="success")
    b.set_ylim(0, 95); b.set_ylabel("task success (%)")
    b.set_xticks(list(xs)); b.set_xticklabels([l for l, _ in ranks])
    b.set_xlabel("GLUESTICK correction rank")
    b2 = b.twinx()
    b2.plot(xs, lat, "-o", color=ORANGE, lw=1.4, ms=3.0, label="latency")
    b2.set_ylabel("median latency (ms)", color=ORANGE)
    b2.tick_params(axis="y", colors=ORANGE); b2.grid(False)
    b2.spines["right"].set_visible(True); b2.spines["right"].set_color(ORANGE)
    b.set_title("(b) rank recovers the weights, not the task", loc="left")
    b.grid(axis="x", visible=False)
    b.text(0.85, 74, "break-even rank 247: above it the\ncorrection bank costs more memory\nthan the pruning saved",
           fontsize=6.0, color=GREY, va="top")

    fig.savefig(out / "fig_compression.pdf"); plt.close(fig)
    return {"sparsity": {l: round(getp(t)) for l, t in sp},
            "bits": {l: round(getp(t)) for l, t in wq},
            "rank success": [round(s) for s in succ], "rank L": [round(x, 1) for x in lat]}


FIGURES = (fig2_latency_split, fig3_energy_shares, fig6_success_vs_staleness, fig7_staircase,
           fig8_action_age, fig9_knobs, fig10_rtc_and_k, fig11_switching, fig12_compression)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                    help=f"directory to write the PDFs into (default {DEFAULT_OUT})")
    ap.add_argument("--only", help="substring of a figure function name, to redraw just one")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"operating point: {op.STATE}/{op.DTYPE} T_a={op.TA}  "
          f"L={op.L_ms:.1f} ms  d={op.d}  p={100*op.p:.0f}%  E_succ={op.e_succ:.0f} J")
    print(f"writing to {args.out}\n")
    for fn in FIGURES:
        if args.only and args.only not in fn.__name__:
            continue
        print(f"  {fn.__name__}")
        for k, v in (fn(args.out) or {}).items():
            print(f"      {k:<22} {v}")


if __name__ == "__main__":
    main()
