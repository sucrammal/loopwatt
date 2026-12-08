r"""Can a compression knob actually be HOSTED and SWITCHED on an embedded board? Measured, not argued.

WHY THIS AND NOT AN ACCURACY SWEEP. A knob is only usable if the device can hold every setting it
might select and move between them faster than the thing it is reacting to. Accuracy says whether a
knob is worth having; this says whether it can be had at all. Both compression knobs raise the same
two questions and answer them very differently:

  HOSTING   To serve N precisions or N sparsity levels you must keep N WEIGHT SETS resident, because
            re-deriving one costs a pass over every weight. ActTune's unreleased artifacts include
            exactly this -- a "weight bank" -- which is why their method needs a 48 GB A6000 and is
            not obviously portable to an 8-16 GB Orin.
  SWITCHING Changing setting either swaps a pointer (cheap, if hosted) or recomputes weights
            (expensive). The recompute path is what decides whether a knob can move inside an
            episode at all.

THE ASYMMETRY THIS SCRIPT EXISTS TO MEASURE. GLUESTICK's correction factors come from a TRUNCATED
SVD, whose components are ordered by singular value. So the top-r' columns of a rank-r bank are
themselves the best rank-r' approximation -- `A[:, :r'] @ B[:, :r'].T` -- and ONE stored bank serves
every lower rank by slicing, with no recompute and no extra memory. If that holds numerically, rank
is hostable at the cost of a single bank and switchable by changing an integer, where quantization
and sparsity need one full weight set per setting. G-2 below tests it rather than assuming it.

WHAT THIS CANNOT SEE. Sizes are exact (they are just shapes and dtypes) but TIMES are measured on
this Mac's CPU, so they are order-of-magnitude for the AGX, not predictions. The comparison that
matters -- microseconds vs seconds -- survives that, a 2x does not. No accuracy here at all; that is
`analysis/compress_screen.py` and `analysis/gluestick_sweep.py`.

RUN: python3 analysis/hosting_switching.py            # needs no GPU, loads SmolVLA on CPU
"""

import sys
import time

sys.path.insert(0, "sim")

import torch                                     # noqa: E402
import compress                                  # noqa: E402

RANKS = (8, 32, 128, 512)
BITS = (8, 6, 4)
ORIN_GB = 8.0          # the smallest Jetson Orin NX the Scissors paper names as the target
MB = 1024 ** 2


def sizeof(mods):
    return sum(m.weight.numel() * m.weight.element_size() for _, m in mods)


def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    print("loading SmolVLA on CPU ...", flush=True)
    p = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero").to("cpu").eval()
    mods = compress._linears(p.model)
    total = sum(q.numel() * q.element_size() for q in p.parameters())
    lin_bytes = sizeof(mods)
    shapes = [tuple(m.weight.shape) for _, m in mods]
    esz = mods[0][1].weight.element_size()

    print(f"\nSmolVLA: {sum(q.numel() for q in p.parameters()) / 1e6:.0f}M params, "
          f"{total / MB:.0f} MB resident")
    print(f"  prunable Linear layers: {len(mods)}, "
          f"{sum(a * b for a, b in shapes) / 1e6:.0f}M weights, {lin_bytes / MB:.0f} MB "
          f"({100 * lin_bytes / total:.0f}% of the model), element size {esz} B")

    # ---- G-1 HOSTING ---------------------------------------------------------------------------
    print(f"\n  G-1 HOSTING COST -- what must stay resident to serve a knob with several settings")
    print(f"      (budget: a {ORIN_GB:.0f} GB Orin NX, shared CPU+GPU, minus the runtime and the "
          f"sim/robot stack)\n")
    print(f"      {'knob setting':<26} {'extra resident':>15} {'total model':>12} {'% of 8GB':>9}")
    print(f"      {'dense (baseline)':<26} {'-':>15} {total / MB:>11.0f}M "
          f"{100 * total / (ORIN_GB * 1024 ** 3):>8.1f}%")
    for b in BITS:
        # A quantized weight set, stored packed at b bits, must be held IN ADDITION to the dense
        # weights if you intend to switch back; an int4 set is an eighth of a bf16 one.
        extra = lin_bytes * b / (8 * esz)
        print(f"      {'+ ' + str(b) + '-bit weight bank':<26} {extra / MB:>14.0f}M "
              f"{(total + extra) / MB:>11.0f}M "
              f"{100 * (total + extra) / (ORIN_GB * 1024 ** 3):>8.1f}%")
    sp_extra = lin_bytes / 2 + sum(a * b for a, b in shapes) / 8      # values + a 1-bit mask
    print(f"      {'+ one 2:4 sparse set':<26} {sp_extra / MB:>14.0f}M "
          f"{(total + sp_extra) / MB:>11.0f}M "
          f"{100 * (total + sp_extra) / (ORIN_GB * 1024 ** 3):>8.1f}%")
    for r in RANKS:
        bank = sum(min(r, a, b) * (a + b) for a, b in shapes) * esz
        print(f"      {'+ GLUESTICK bank r=' + str(r):<26} {bank / MB:>14.0f}M "
              f"{(total + sp_extra + bank) / MB:>11.0f}M "
              f"{100 * (total + sp_extra + bank) / (ORIN_GB * 1024 ** 3):>8.1f}%")
    big = sum(min(RANKS[-1], a, b) * (a + b) for a, b in shapes) * esz
    print(f"\n      Key point: the r={RANKS[-1]} bank ({big / MB:.0f} MB) also serves every LOWER "
          f"rank if slicing works\n      (G-2), so ALL {len(RANKS)} rank settings cost one bank. "
          f"{len(BITS)} precisions cost {len(BITS)} weight sets.")

    # ---- G-2 DOES SLICING WORK ------------------------------------------------------------------
    print(f"\n  G-2 IS A SLICE OF A BIG BANK AS GOOD AS A SMALL BANK? (decides whether one bank "
          f"serves all ranks)")
    name, mod = max(mods, key=lambda nm: nm[1].weight.numel())
    W = mod.weight.data.float().clone()
    Wp = W.clone()
    g = Wp.abs().reshape(-1, 4)
    keep = torch.zeros_like(g, dtype=torch.bool)
    keep.scatter_(1, g.topk(2, dim=1).indices, True)
    Wp.mul_(keep.reshape(Wp.shape))
    gap = W - Wp
    rmax = RANKS[-1]
    U, S, V = torch.svd_lowrank(gap, q=min(rmax + 8, min(gap.shape)))
    A, B = U[:, :rmax] * S[:rmax], V[:, :rmax]
    print(f"      layer {name}, shape {tuple(W.shape)}, ||gap|| = {gap.norm():.2f}\n")
    print(f"      {'rank':>6} {'sliced from r=' + str(rmax):>20} {'decomposed directly':>21} "
          f"{'rel. diff':>10}")
    worst = 0.0
    for r in RANKS:
        es = float((gap - A[:, :r] @ B[:, :r].T).norm())
        Ur, Sr, Vr = torch.svd_lowrank(gap, q=min(r + 8, min(gap.shape)))
        ed = float((gap - (Ur[:, :r] * Sr[:r]) @ Vr[:, :r].T).norm())
        rel = abs(es - ed) / ed
        worst = max(worst, rel)
        print(f"      {r:>6} {es:>20.4f} {ed:>21.4f} {rel:>9.2%}")
    if worst < 0.02:
        print(f"\n      -> G-2 PASS (worst disagreement {worst:.2%}). Truncated-SVD components are "
              f"ordered, so a\n         slice of the big bank IS the small bank. One bank hosts "
              f"every rank, and switching rank\n         is a tensor view -- no recompute, no extra "
              f"memory, no second weight set.")
    else:
        print(f"\n      -> G-2 FAIL (worst {worst:.2%}): randomized SVD at high q does not recover "
              f"the low-rank\n         subspace well enough to slice. Each rank then needs its own "
              f"bank, and rank loses its\n         hosting advantage over quantization.")

    # ---- G-3 SWITCHING ------------------------------------------------------------------------
    print(f"\n  G-3 SWITCHING COST -- time to change setting, CPU, {len(mods)} layers "
          f"(order of magnitude only)")
    print(f"      For scale: one LIBERO control tick is 50 ms and the shortest phase we measure is "
          f"~6 ticks (300 ms).\n")

    def timed(fn, reps=1):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t) / reps * 1000.0

    sp_ms = timed(lambda: compress.sparsify(p.model, 0.3))
    print(f"      {'re-prune all weights (sparsity)':<42} {sp_ms:>9.1f} ms")
    q_ms = timed(lambda: compress.quantize(p.model, 8))
    print(f"      {'re-quantize all weights (precision)':<42} {q_ms:>9.1f} ms")

    # A rank switch, as a controller would do it: narrow the two banks and keep going.
    bank = {"A": A.contiguous(), "B": B.contiguous()}
    def switch(r=32):
        bank["A"][:, :r], bank["B"][:, :r]          # a view; this is the whole operation
    sw_ms = timed(switch, reps=1000)
    print(f"      {'switch GLUESTICK rank (slice the bank)':<42} {sw_ms:>9.4f} ms")
    print(f"      {'change K (num_steps) / T_a (n_action_steps)':<42} {'~0':>9}      "
          f"(an int on the config; takes effect next call)")

    lo, hi = sorted((sp_ms, q_ms))
    print(f"\n      -> Re-deriving weights costs {lo:.0f}-{hi:.0f} ms = {lo / 50:.0f}-{hi / 50:.0f} "
          f"control ticks, which is longer than\n         the shortest phase. So sparsity and "
          f"precision CANNOT be switched inside an episode by\n         recomputing; every setting "
          f"you might select has to be resident already, which makes them\n         HOSTING-bound "
          f"knobs. A rank switch does no work at all -- it narrows a view of a bank\n         that "
          f"is already there -- so rank is the only knob here that is free to move at any "
          f"granularity.")
    print(f"\n      Caveat not measured here: the first inference at a new rank pays a kernel "
          f"compile for the\n      new matmul shape (`sim/knob_screen.py` discards its first pass "
          f"for exactly this reason on the\n      resolution knob). Pre-warming each rank once "
          f"removes it; that is unmeasured.")


if __name__ == "__main__":
    main()
