"""Grade H5 v2 against the gates pre-registered in sim/run_h5_v2.sh.

The gates are read off that file's header, not invented here. G-2 is the discriminating
test: precision and constraint-dimensionality predict opposite signs for the same contrast.
"""
import csv, collections, random, pathlib
random.seed(0)
ROOT = pathlib.Path(__file__).resolve().parent.parent
DOF = {("libero_spatial","0"): (0, "grasped"), ("libero_object","0"): (0, "grasped"),
       ("libero_goal","7"):    (1, "articulated"), ("libero_goal","5"): (6, "free contact")}

cells = collections.defaultdict(dict)
for r in csv.DictReader(open(ROOT / "sim/results/h5_v2.csv")):
    cells[(r["suite"], r["task_id"], int(r["d"]))][r.get("init_state") or r["episode"]] = int(r["success"])

def pct(c): return 100.0 * sum(c.values()) / len(c)
def slope(a, b, dd, B=20000):
    sh = sorted(set(a) & set(b))
    obs = (sum(a[s] for s in sh) - sum(b[s] for s in sh)) / len(sh) * 100 / dd
    bs = sorted((sum(a[s] for s in p) - sum(b[s] for s in p)) / len(p) * 100 / dd
                for p in ([random.choice(sh) for _ in sh] for _ in range(B)))
    return obs, bs[int(.025*B)], bs[int(.975*B)], bs

tasks, dropped, S = [], [], {}
print("\nG-1 USABILITY -- d=2 must land in 60-90% or the task is dropped\n")
for (su, ti), (dof, lab) in sorted(DOF.items(), key=lambda x: x[1][0]):
    c2 = cells.get((su, ti, 2))
    if not c2: continue
    p2 = pct(c2)
    ok = 60 <= p2 <= 90
    print(f"   {su}[{ti}]  d=2 {p2:5.1f}%   {'PASS' if ok else 'DROPPED -- no headroom'}")
    (tasks if ok else dropped).append((su, ti, dof, lab))

print("\nG-4 SANITY + slopes (paired bootstrap over shared initial states)\n")
for su, ti, dof, lab in tasks:
    c2, c6, c12 = (cells.get((su, ti, d)) for d in (2, 6, 12))
    if not (c2 and c12): continue
    mono = pct(c2) >= pct(c12)
    o, lo, hi, bs = slope(c2, c12, 10)
    S[(su, ti)] = (o, lo, hi, bs, dof, lab)
    mid = f"{pct(c6):5.1f}%" if c6 else "   -- "
    print(f"   {su}[{ti}:{lab:<12}] d2 {pct(c2):5.1f}%  d6 {mid}  d12 {pct(c12):5.1f}%"
          f"   slope {o:+5.2f} [{lo:+5.2f},{hi:+5.2f}]   {'' if mono else '<- G-4 FAIL, not monotone'}")

k5, ks = ("libero_goal","5"), ("libero_spatial","0")
print("\nG-2 THE DISCRIMINATING TEST -- slope(goal[5] free contact) - slope(spatial[0] grasped)\n")
if k5 in S and ks in S:
    d = [a - b for a, b in zip(S[k5][3], S[ks][3])]
    d.sort(); lo, hi = d[int(.025*len(d))], d[int(.975*len(d))]
    obs = S[k5][0] - S[ks][0]
    v = ("supports CONSTRAINT DIMENSIONALITY and contradicts the precision attribution" if lo > 0
         else "supports PRECISION and refutes H5" if hi < 0
         else "UNRESOLVED at this n -- do not read the sign")
    print(f"   difference {obs:+5.2f} pts/tick   95% CI [{lo:+5.2f}, {hi:+5.2f}]\n   -> {v}")
else:
    print("   one of the two tasks was dropped at G-1; the discriminating test cannot run")

print("\nG-3 ORDERING -- must be monotone in retained DOF\n")
order = sorted(S.items(), key=lambda kv: kv[1][0])
for (su, ti), (o, lo, hi, _, dof, lab) in order:
    print(f"   {o:+5.2f} [{lo:+5.2f},{hi:+5.2f}]  {su}[{ti}]  {dof} DOF {lab}")
dofs = [v[4] for _, v in order]
print(f"\n   observed DOF order {dofs} -> {'MONOTONE, G-3 PASS' if dofs == sorted(dofs) else 'NOT monotone, G-3 FAIL'}")
if dropped: print(f"\n   dropped at G-1: {[f'{s}[{t}]' for s,t,_,_ in dropped]}")
print()
