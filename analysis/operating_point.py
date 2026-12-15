"""ONE operating point, every derived number computed from it.

Why this file exists: a reviewer found 300 J, 268 J and 355 J for E_succ in the same write-up,
and arm shares of 77.1%, 77.2% and 74.9%. Each was individually defensible and they came from
different states, horizons and definitions. Mixing them is indefensible, so the poster and the
outline now quote this script and nothing else.

THE OPERATING POINT is the E_succ-optimal state on the measured frontier, at the horizon the
success curve was actually measured at. Both halves of that matter: pricing a T_a=20 energy
against a T_a=10 accuracy curve is what produced the mismatch in the first place.

RUN: sim/.venv/bin/python analysis/operating_point.py
"""
import csv, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from e_succ_frontier import (E_ARM_OK_J, E_ARM_FAIL_J, STEPS_OK, STEPS_FAIL, success_rate)

STATE, DTYPE, TA, HZ = "MAXN_gpu1300_emccap2133", "trt_fp16_expert", 10, 20.0
ROOT = pathlib.Path(__file__).resolve().parent.parent

row = next(r for r in csv.DictReader(open(ROOT / "results/smolvla_feasibility.csv"))
           if r["tag"] == STATE and r["dtype"] == DTYPE and r["run"] == "chunk_k1")
L_ms   = float(row["lat_med_ms"])
P_busy = float(row["busy_AGX_MODULE_mW"]) / 1000.0
P_idle = float(row["idle_AGX_MODULE_mW"]) / 1000.0

win_ms     = TA * (1000.0 / HZ)                       # one chunk's control window
duty       = L_ms / win_ms
e_busy     = P_busy * L_ms / 1000.0                   # J spent computing
e_idle     = P_idle * (win_ms - L_ms) / 1000.0        # J spent idling at the floor
e_chunk    = e_busy + e_idle
removable  = (P_busy - P_idle) * L_ms / 1000.0        # the most any kernel can take out
d          = int(-(-L_ms // (1000.0 / HZ)))
p          = success_rate(d)
c_ok, c_fail = -(-STEPS_OK // TA), -(-STEPS_FAIL // TA)

soc_att = p * e_chunk * c_ok + (1 - p) * e_chunk * c_fail      # SoC J per attempt
arm_att = p * E_ARM_OK_J + (1 - p) * E_ARM_FAIL_J              # arm J per attempt
e_succ  = (soc_att + arm_att) / p


# Printing lives in main() so that analysis/make_figures.py can import the numbers above
# instead of recomputing them -- one operating point, one place it is derived.
def main():
    W = 58
    print(f"\nOPERATING POINT  {STATE} / {DTYPE} / T_a={TA} / {HZ:.0f} Hz")
    print(f"  libero_spatial[0], K=1, RTC guided ZEROS. Quote ONLY these numbers.\n")
    def line(k, v): print(f"  {k:<{W}}{v}")
    line("median latency L", f"{L_ms:.1f} ms")
    line("staleness d = ceil(L / 50 ms)", f"{d}")
    line("success p at that d (n=50, shared states)", f"{100*p:.0f}%")
    print()
    line("control window (T_a / Hz)", f"{win_ms:.0f} ms")
    line("busy power / idle power", f"{P_busy:.2f} W / {P_idle:.2f} W")
    line("DUTY CYCLE", f"{100*duty:.1f}% busy, {100*(1-duty):.1f}% idle")
    line("energy per chunk", f"{e_chunk:.3f} J  ({e_busy:.3f} busy + {e_idle:.3f} idle)")
    line("  of which busy / idle", f"{100*e_busy/e_chunk:.1f}% / {100*e_idle/e_chunk:.1f}%")
    line("MOST ANY KERNEL CAN REMOVE  (P_busy-P_idle)*L", f"{removable:.3f} J = {100*removable/e_chunk:.1f}% of SoC energy")
    print()
    line("chunks per attempt (ok / fail)", f"{c_ok:.0f} / {c_fail:.0f}")
    line("SoC energy per attempt", f"{soc_att:.1f} J")
    line("arm energy per attempt (MODELLED)", f"{arm_att:.1f} J")
    line("E_succ", f"{e_succ:.0f} J")
    line("  arm share of E_succ   (MODELLED)", f"{100*arm_att/(soc_att+arm_att):.1f}%")
    line("  SoC share of E_succ", f"{100*soc_att/(soc_att+arm_att):.1f}%")
    print()
    free_all = (soc_att / (soc_att + arm_att))
    free_cmp = free_all * (removable / e_chunk)
    line("if ALL SoC energy vanished, E_succ falls by", f"{100*free_all:.1f}%   (MODELLED: needs the arm number)")
    line("FREE COMPUTE: the reachable part only", f"{100*free_cmp:.1f}%   (MODELLED: needs the arm number)")
    line("MODEL-FREE BOUND on any kernel win", f"{100*removable/e_chunk:.1f}% of SoC energy, arm or no arm")
    print("\n  The two bounds differ in kind. 13.5%-class numbers are arithmetic on measured rail")
    print("  power. Anything quoted as a share of E_succ passes through the actuator model, whose")
    print("  constants are flagged measured=False -- so those are upper bounds, not estimates.\n")

    # ---------------------------------------------------------------- state sensitivity
    # The duty-cycle dilution is NOT a constant of the board. A low-clock state idles at a power
    # close to its busy power, so almost none of its energy is reachable; a high-clock state has a
    # much better busy/idle contrast. The old write-up quoted 13.5% from MAXN_gpu408 at T_a=20 while
    # pricing everything else at the state below, which is where the mismatch came from.
    print("  STATE SENSITIVITY of the duty-cycle bound (this is not a constant of the board):\n")
    print(f"  {'state':<34}{'T_a':>4}{'L ms':>8}{'P_busy':>8}{'P_idle':>8}{'duty':>7}{'removable':>11}")
    for tag, dt, ta in (("MAXN_gpu1300_emccap2133", "trt_fp16_expert", 10),
                        ("MAXN_gpu408",             "trt_fp16_expert", 20),
                        ("MAXN_gpu408",             "trt_fp16_expert", 10),
                        ("MAXN_gpu1300_emccap2133", "trt_fp16_expert", 20)):
        r = next(x for x in csv.DictReader(open(ROOT / "results/smolvla_feasibility.csv"))
                 if x["tag"] == tag and x["dtype"] == dt and x["run"] == "chunk_k1")
        l, pb, pi = float(r["lat_med_ms"]), float(r["busy_AGX_MODULE_mW"])/1e3, float(r["idle_AGX_MODULE_mW"])/1e3
        w = ta * (1000.0 / HZ)
        ec = pb*l/1e3 + pi*(w-l)/1e3
        rm = (pb-pi)*l/1e3
        star = "  <- operating point" if (tag, ta) == (STATE, TA) else ""
        print(f"  {tag:<34}{ta:>4}{l:>8.1f}{pb:>8.2f}{pi:>8.2f}{100*l/w:>6.1f}%{100*rm/ec:>10.1f}%{star}")
    print("\n  So 'most SoC energy is unreachable' is TRUE EVERYWHERE but its magnitude is")
    print("  state-specific: 30.2% of SoC energy is reachable at our operating point, 13.5% at the")
    print("  low-clock state the earlier draft quoted. Report the operating point's number.\n")


if __name__ == "__main__":
    main()
