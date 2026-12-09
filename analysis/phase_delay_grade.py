r"""Grade phase-conditioned delay: which task phases tolerate a slow clock, and what duty cycle?

WHY THIS IS THE CONTROLLER EXPERIMENT AND THE COMPRESSION KNOBS WERE NOT. The project spent weeks
looking for an ALGORITHMIC knob with accuracy range (K, T_a, resolution, VLM depth, sparsity,
quantization, GLUESTICK rank). Every one was degenerate or a cliff. But the knob a controller needs
was already in hand -- the POWER STATE -- and what was missing was a TRIGGER: a signal that says
when a slow clock is affordable. Phase is that trigger, and this measures its strength directly.

THE DESIGN. Run d=2 (100 ms) for the whole episode except one named phase, which runs d=14
(700 ms) -- a 7x latency increase. If a phase tolerates that, a controller may drop the clock there;
if it does not, the clock must stay high. `none` is the all-fast reference and `all` is the
all-slow floor. Paired on `episode_index`, which selects the initial state, so exact McNemar on the
discordant episodes is licensed and is far more powerful than comparing two rates at n=50.

WHAT DECIDES WHETHER THE CONTROLLER IS WORTH BUILDING: the DUTY CYCLE, not the per-phase result.
A phase that tolerates delay but occupies 2% of the episode cannot pay for a controller. Mean phase
durations over 60 episodes of `phase_delay.csv`: reach 64.2%, retreat 22.9%, place 6.7%, grasp 4.0%,
transport 1.8%, release 0.3%. So `reach` alone decides two thirds of the episode and `retreat`
decides most of the rest -- those two are the only phases whose verdicts materially move the prize.

WHAT THIS STRUCTURALLY CANNOT SEE.
  1. One task, `libero_spatial[0]` -- inherits B3. The second-task result showed the delay curve's
     knee moves between tasks, so a phase's tolerance may move too.
  2. ACCURACY ONLY. It licenses a latency budget per phase; it does not price it in joules. That
     needs the power table and the clock-switch cost (441 ms to stabilise a devfreq change, G3),
     which is the binding feasibility question: a phase shorter than ~0.9 s cannot be switched into.
  3. Two delay levels, so a phase is "tolerant" at d=14 or not. The boundary inside 2..14 is
     unmeasured.

RUN: python3 analysis/phase_delay_grade.py sim/results/phase_retreat.csv
"""

import collections
import csv
import sys


from stats import mcnemar, wilson

# Mean share of a SUCCESSFUL episode. The first version of this table averaged over ALL episodes
# and read retreat at 22.9%, which was an artifact: a failed episode runs the full 280 steps and a
# lost policy spends ~83 of them flailing in `retreat`, while a SUCCESSFUL episode ends at task
# completion and reaches retreat for ~4 steps, usually 0. Averaging the two inflated retreat by
# ~6x and produced a duty-cycle claim that does not exist. Shares below are over successes only.
SHARE = {"reach": 73.9, "retreat": 5.0, "place": 8.2, "grasp": 5.0, "transport": 2.2,
         "release": 0.4}
# n=10 seed-1000 pilot (sim/results/phase_delay.csv), for the replicate check and for context.
PILOT = {"none": (9, 10), "all": (0, 10), "reach": (0, 10), "place": (6, 10),
         "grasp": (9, 10), "transport": (9, 10)}
SWITCH_STABILISE_MS = 441.0      # devfreq clock change, measured n=40 in P1's G3
DT_MS = 50.0


def main(path):
    cells = collections.defaultdict(dict)
    exposed = collections.defaultdict(lambda: [0, 0])   # phase -> [episodes exposed, of successes]
    meta = {}
    for r in csv.DictReader(open(path)):
        ph, ok = r["phase_hi"], int(r["success"])
        cells[ph][int(r["episode"])] = ok
        meta[ph] = (float(r["d_lo"]), float(r["d_hi"]))
        # Did the HIGH delay ever actually launch a chunk in this episode? `chunk_d` counts chunks
        # by the delay they were launched under, so a cell where d_hi never appears is a cell
        # where the treatment was never applied and whose "no difference" means nothing.
        hi_d = int(round(float(r["d_hi"]) / DT_MS))
        n_hi = int(dict(x.split(":") for x in r["chunk_d"].split("|") if ":" in x).get(str(hi_d), 0))
        if n_hi:
            exposed[ph][0] += 1
            exposed[ph][1] += ok
    if not cells:
        print(f"no rows in {path}")
        return
    lo, hi = next(iter(meta.values()))
    print(f"Phase-conditioned delay, libero_spatial[0], d={lo / DT_MS:.0f} "
          f"({lo:.0f} ms) everywhere except the named phase at d={hi / DT_MS:.0f} ({hi:.0f} ms)\n")

    ref = cells.get("none")
    if not ref:
        print("no `none` reference cell -- nothing is gradeable without it")
        return

    print("  G-0 WAS THE TREATMENT EVER APPLIED? A phase the arm reaches only after the task has\n"
          "      already ended cannot be tested by slowing it down -- the arm never gets there, the\n"
          "      run is bit-identical to the reference, and 'no difference' is vacuous.\n")
    print(f"    {'phase':<12} {'episodes exposed':>17} {'of which succeeded':>19} {'verdict':>28}")
    vacuous = set()
    for ph in sorted(cells):
        if ph in ("none", "all"):
            continue
        n_exp, n_ok = exposed[ph]
        n_succ = sum(cells[ph].values())
        ratio = n_ok / n_succ if n_succ else 0.0
        bad = ratio < 0.5
        if bad:
            vacuous.add(ph)
        print(f"    {ph:<12} {f'{n_exp}/{len(cells[ph])}':>17} {f'{n_ok}/{n_succ}':>19} "
              f"{('VACUOUS - not tested' if bad else 'genuinely exposed'):>28}")
    if vacuous:
        print(f"\n    -> G-0 FAIL for {', '.join(sorted(vacuous))}: fewer than half the SUCCESSFUL\n"
              f"       episodes ever ran a chunk at the high delay, so those cells measure nothing.\n"
              f"       Do not read their p-values as tolerance. Everything below excludes them.")
    else:
        print("\n    -> G-0 PASS: every conditioned phase was genuinely exposed.")

    print(f"\n  {'phase at d_hi':<14} {'share':>7} {'success':>10} {'rate':>6} "
          f"{'95% Wilson':>16} {'discordant':>11} {'p vs none':>10}")
    verdict = {}
    for ph in sorted(cells, key=lambda p: -SHARE.get(p, 0)):
        v = cells[ph]
        k, n = sum(v.values()), len(v)
        wl, wh = wilson(k, n)
        share = SHARE.get(ph)
        if ph == "none":
            print(f"  {'(none, ref)':<14} {'--':>7} {str(k) + '/' + str(n):>10} "
                  f"{100 * k / n:>5.0f}% [{100 * wl:>5.1f},{100 * wh:>5.1f}] "
                  f"{'reference':>11} {'--':>10}")
            continue
        p, ab, ba, m = mcnemar(ref, v)
        verdict[ph] = (p >= 0.05, share, k / n)
        print(f"  {ph:<14} {(f'{share:.1f}%' if share else '?'):>7} "
              f"{str(k) + '/' + str(n):>10} {100 * k / n:>5.0f}% "
              f"[{100 * wl:>5.1f},{100 * wh:>5.1f}] {str(ab) + '-' + str(ba):>11} "
              f"{p:>10.4f}{'' if p >= 0.05 else '  <- resolved WORSE'}")

    # ---- G-1 ------------------------------------------------------------------------------------
    print("\n  G-1 IS THE DUTY CYCLE BIG ENOUGH? A phase is TOLERANT if it does not resolve worse")
    print("      than the all-fast reference. Sum the shares of the tolerant phases.")
    tol = {p: s for p, (ok, s, _) in verdict.items() if ok and s and p not in vacuous}
    inx = {p: s for p, (ok, s, _) in verdict.items() if not ok and s}
    pilot_tol = {p: SHARE[p] for p in ("grasp", "transport")
                 if p not in verdict and p in PILOT and PILOT[p][0] / PILOT[p][1] >= 0.9}
    print(f"\n      tolerant at n=50 : {', '.join(f'{p} {s:.1f}%' for p, s in tol.items()) or 'none'}")
    if pilot_tol:
        print(f"      tolerant at n=10 : "
              f"{', '.join(f'{p} {s:.1f}%' for p, s in pilot_tol.items())}  (pilot only, weaker)")
    print(f"      NOT tolerant     : {', '.join(f'{p} {s:.1f}%' for p, s in inx.items()) or 'none'}")
    duty = sum(tol.values())
    duty_all = duty + sum(pilot_tol.values())
    print(f"\n      duty cycle, n=50 phases only : {duty:.1f}% of the episode")
    print(f"      duty cycle, incl. n=10 pilot  : {duty_all:.1f}% of the episode")
    if duty_all >= 20.0:
        print(f"      -> G-1 PASS. A phase-conditioned clock has {duty_all:.1f}% of the episode to\n"
              f"         work with, which is a real prize rather than a rounding error. Price it in\n"
              f"         joules next; the accuracy licence is established.")
    else:
        print(f"      -> G-1 FAIL. Only {duty_all:.1f}% of the episode tolerates a slow clock, so the\n"
              f"         controller cannot pay for itself. Report the negative and stop.")

    # ---- G-2 ------------------------------------------------------------------------------------
    print("\n  G-2 THE REFERENCE REPLICATES against the n=10 pilot of the same configuration:")
    k, n = sum(ref.values()), len(ref)
    pk, pn = PILOT["none"]
    pl, ph_ = wilson(pk, pn)
    inside = pl <= k / n <= ph_
    print(f"      this run {k}/{n} = {100 * k / n:.0f}%   pilot {pk}/{pn} = {100 * pk / pn:.0f}% "
          f"95% Wilson [{100 * pl:.1f}, {100 * ph_:.1f}]")
    print(f"      -> G-2 {'PASS (inside)' if inside else 'FAIL: outside the pilot interval, so seed/n variance exceeds the design'}")

    # ---- G-3 ------------------------------------------------------------------------------------
    print("\n  G-3 SWITCHING FEASIBILITY -- can a clock change actually fit in a tolerant phase?")
    print(f"      A devfreq clock change takes {SWITCH_STABILISE_MS:.0f} ms to stabilise (P1 G3, n=40),")
    print(f"      so a phase must last well beyond that to be switched INTO and back out of.")
    print(f"\n      {'phase':<12} {'share':>7} {'mean steps':>11} {'duration ms':>12} {'fits?':>22}")
    total_steps = 170.6                       # sum of the mean phase durations in phase_delay.csv
    for ph in sorted(set(list(tol) + list(pilot_tol)), key=lambda p: -SHARE.get(p, 0)):
        steps = SHARE[ph] / 100.0 * total_steps
        dur = steps * DT_MS
        fits = dur >= 2 * SWITCH_STABILISE_MS
        print(f"      {ph:<12} {SHARE[ph]:>6.1f}% {steps:>11.1f} {dur:>12.0f} "
              f"{('yes' if fits else 'NO -- shorter than 2 switches'):>22}")
    fit_duty = sum(SHARE[p] for p in set(list(tol) + list(pilot_tol))
                   if SHARE[p] / 100.0 * total_steps * DT_MS >= 2 * SWITCH_STABILISE_MS)
    print(f"\n      SWITCHABLE duty cycle: {fit_duty:.1f}% of the episode "
          f"(tolerant AND long enough to switch)")
    print(f"      -> G-3 {'PASS' if fit_duty >= 20.0 else 'FAIL'}: "
          f"{'the prize survives the switching cost.' if fit_duty >= 20.0 else 'the tolerant phases are too short to switch into; the accuracy licence cannot be collected.'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/phase_retreat.csv")
