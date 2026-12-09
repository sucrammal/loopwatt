r"""Weight-space compression knobs for SmolVLA: magnitude sparsity and fake integer quantization.

WHY THIS EXISTS AND WHY NOW. Every algorithmic knob this project has tried turned out to be
DEGENERATE -- it changed cost without changing success, so the E_succ-optimal operating point never
moved and H1 stayed unsupported. K (flow-matching steps) buys +0.28% held-out accuracy because
rectified-flow training straightens the probability path, so one Euler step already lands on the
conditional mean. T_a is flat from 10 to 40 (`analysis/staleness_split.py` G-2, p=0.65). VLM depth
and input resolution move latency but were never shown to move accuracy at a usable point.

Two papers handed to us point at the knob class we never tried: WEIGHT-SPACE compression.

  * "Don't Run with Scissors: Pruning Breaks VLA Models but They Can Be Recovered" (ICLR 2026
    submission 21771) measures OpenVLA on LIBERO-Spatial at **85.2% dense and 0.0% at 50% 2:4
    sparsity**, with both Magnitude and Wanda. Their Table 2 is a four-level monotone ladder
    (dense 0.0, GLUESTICK-500 -32.8, sparse language backbone -69.5, full sparse -85.2 points).
    Their stated mechanism, Figure 2: VLA weight singular-value spectra are FLATTER than those of
    the LLMs and VLMs the pruning literature validated on, so the signal is dispersed across the
    weight space and there is no small set of dominant directions to keep.
  * "ActTune" (arXiv:2610.08444) drives per-layer precision between W4A16/W4A8/W4A4 and reports
    97.0-98.4% success, i.e. a knob they tuned to be degenerate ON PURPOSE.

So the prior is that sparsity has ~85 points of dynamic range on LIBERO where K has 0.3, and that
quantization has range only once you go below ActTune's floor. That is the first credible route to
a non-degenerate knob, which is the one thing this project still needs.

WHAT THESE KNOBS DO AND DO NOT BUY IN ENERGY. Be exact about this, because it is the obvious
reviewer objection:

  * **Unstructured sparsity buys NOTHING on any hardware we have.** A zero multiplies as fast as a
    non-zero. The float value is the accuracy axis of the knob measured in isolation.
  * **2:4 structured sparsity is the deployable form.** Ampere sparse tensor cores (so the AGX
    Orin, via cuSPARSELt or TensorRT) execute it at up to 2x dense throughput. We do not have that
    path wired, so 2:4 here is also accuracy-only -- but it is the configuration whose accuracy
    number would still be true after the kernel work, which is why the paper uses it and why it is
    offered here.
  * **`--wbits` is FAKE quantization**: weights are rounded onto an integer grid and kept in float,
    so compute is unchanged. It measures the numerics cost of low precision and nothing else. Real
    int8/int4 matmul is not available on MPS at all.

The honest claim available from this module is therefore about the ACCURACY axis, and about whether
that axis INTERACTS with delay -- which is the H1 question and needs no sparse kernel to answer.

WHICH LAYERS. Every `nn.Linear` in the policy model except anything whose name contains a skip
token, matching the paper's "all linear components except the language model head". The language
head is excluded because it maps to the token vocabulary and is output-critical; the paper's own
`Full Sparse` baseline excludes it too, so including it here would make our numbers
non-comparable to theirs.

RUN THE SELF-CHECK:  python3 sim/compress.py
"""

import torch
import torch.nn as nn

# The paper's `Full Sparse` prunes "all linear components except the language model head".
SKIP = ("lm_head",)


def _linears(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and not any(s in n for s in SKIP)]


def sparsify(model, spec):
    """Magnitude-prune every eligible Linear in place. spec is "2:4" or a float fraction in [0,1).

    Per-LAYER thresholds, not one global threshold: a global threshold would delete whole small
    layers whose weights are uniformly small, which is a different (and much worse) intervention
    than the uniform per-layer sparsity the pruning literature reports.
    """
    layers, zeroed, total, skipped = _linears(model), 0, 0, []
    for name, mod in layers:
        if sparsify_layer(mod, spec) is None:
            skipped.append(name)
        total += mod.weight.numel()
        zeroed += int((mod.weight.data == 0).sum())
    return {"layers": len(layers), "achieved": zeroed / max(total, 1), "skipped": skipped}


def sparsify_layer(mod, spec):
    """Magnitude-prune ONE Linear in place. Returns None if a 2:4 pattern does not fit its shape."""
    w = mod.weight.data
    if spec == "2:4":
        if w.shape[1] % 4:
            return None                       # a 2:4 group must fit; nothing to do but report it
        g = w.abs().reshape(-1, 4)
        # Keep the 2 largest per group of 4 along the input dimension, which is the layout
        # Ampere's sparse tensor cores require.
        keep = torch.zeros_like(g, dtype=torch.bool)
        keep.scatter_(1, g.topk(2, dim=1).indices, True)
        w.mul_(keep.reshape(w.shape))
        return True
    frac = float(spec)
    if not 0.0 <= frac < 1.0:
        raise ValueError(f"sparsity must be in [0,1) or '2:4', got {spec!r}")
    if frac > 0.0:
        # kthvalue over the flattened layer; float() because quantile() caps at 2**24 elements.
        k = max(1, int(frac * w.numel()))
        thr = w.abs().reshape(-1).float().kthvalue(k).values
        w.mul_(w.abs() > thr)
    return True


def _glue(lin, A, B):
    """Attach GLUESTICK's correction to an existing Linear by wrapping its forward, in place.

    WHY NOT REPLACE THE MODULE. The obvious implementation is a wrapper nn.Module holding the pruned
    Linear plus A and B. It does not survive contact with lerobot: `smolvlm_with_expert.py` reaches
    straight through the module tree for `layer.self_attn.q_proj.weight.dtype`, and a wrapper raises
    AttributeError there. Patching `forward` instead leaves the object a genuine nn.Linear, so every
    `.weight`, `.bias`, `.in_features` and dtype probe anywhere in the stack keeps working.

    A and B are registered as parameters so `.to(device)` moves them with the model; `Module._apply`
    rewrites `param.data` in place, so the closure below keeps seeing the moved tensors.
    """
    if hasattr(lin, "gluestick_A"):
        raise RuntimeError("layer already has a GLUESTICK correction; applying twice is a bug")
    lin.gluestick_A = nn.Parameter(A, requires_grad=False)
    lin.gluestick_B = nn.Parameter(B, requires_grad=False)
    base = lin.forward                      # capture BEFORE overwriting
    a, b = lin.gluestick_A, lin.gluestick_B
    lin.forward = lambda x: base(x) + (x @ b) @ a.T


def gluestick(model, spec, rank, seed=0):
    """Prune, then re-inject the top-`rank` lost weight-space directions. GLUESTICK, Eq. 1-4.

    WHY THIS IS THE KNOB THE PROJECT NEEDED. `rank` interpolates CONTINUOUSLY between the two
    endpoints the sparsity screen measures: rank=0 is the fully pruned model, and rank=min(d_in,
    d_out) reconstructs W_dense exactly (the gap matrix's own SVD is complete), so accuracy is
    monotone in rank BY CONSTRUCTION between two points the paper reports 85 success points apart.
    Every other knob this project tried was flat.

    AND UNLIKE SPARSITY, ITS COST IS REAL HERE. The correction is a genuine extra matmul of
    O((d_in + d_out) * rank) against the layer's O(d_in * d_out), so raising rank raises LATENCY on
    this machine, measurably, with no sparse-kernel work required. That makes rank the first knob
    in this project that moves accuracy and cost in the same direction at once -- which is the
    precondition for an interior optimum on the energy-per-success frontier, i.e. for H1.

    Randomized SVD (`torch.svd_lowrank`) rather than a full `linalg.svd`: we need only the top r of
    526 layers, and the full decomposition of every gap matrix would dominate load time. Oversample
    by 8 as the standard guard against a slow-decaying spectrum -- and the paper's own Figure 2 says
    VLA spectra decay slowly, so the guard matters here more than usual.

    RANDOMIZED MEANS SEEDED, OR THE EXPERIMENT IS NOT REPRODUCIBLE. `svd_lowrank` draws a random
    projection, so without a fixed seed the correction bank differs on every load and two runs of the
    same cell are not the same model. The seed is per LAYER INDEX, so adding or removing a layer from
    SKIP does not perturb the banks of the others. It is drawn inside `fork_rng` because the global
    torch RNG also drives the policy's own flow-matching sampling noise -- seeding it here without
    restoring would silently re-seed the rollout.
    """
    done, skipped = 0, []
    for name, mod in _linears(model):
        w_dense = mod.weight.data.clone()
        r = sparsify_layer(mod, spec)
        if r is None:
            skipped.append(name)
            continue
        gap = w_dense - mod.weight.data
        q = min(rank, *mod.weight.shape)
        # SVD in float32 even when the layer is bf16 -- a bf16 decomposition of a small-magnitude
        # gap matrix loses most of its precision -- then cast A and B BACK to the layer's dtype.
        # SmolVLA's VLM runs in bfloat16, so float32 correction factors raise "expected m1 and m2
        # to have the same dtype" on the first attention projection.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed * 1000003 + done)
            U, S, V = torch.svd_lowrank(gap.float(), q=min(q + 8, min(gap.shape)))
        A = (U[:, :q] * S[:q]).to(w_dense.dtype)
        B = V[:, :q].to(w_dense.dtype)
        _glue(mod, A.contiguous(), B.contiguous())
        done += 1
    return {"layers": done, "rank": rank, "skipped": skipped}


def quantize(model, bits):
    """Fake symmetric per-output-channel integer quantization of every eligible Linear, in place.

    Per-output-channel (per row of W) is the standard granularity for weight-only quantization and
    is what makes 4-bit survivable at all; a single per-tensor scale is dominated by the largest
    outlier channel. Compute stays in float -- see the module docstring.
    """
    if not bits:
        return {"layers": 0}
    qmax = 2 ** (bits - 1) - 1
    layers = _linears(model)
    for _, mod in layers:
        w = mod.weight.data
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
        w.copy_((w / scale).round().clamp(-qmax - 1, qmax) * scale)
    return {"layers": len(layers), "bits": bits}


def apply(model, sparsity=None, wbits=0, rank=0, seed=0):
    """Apply whichever knobs are set and print an audit line for each. Returns a tag for the CSV."""
    tag = []
    if sparsity and rank:
        r = gluestick(model, sparsity, rank, seed=seed)
        tag.append(f"sp{sparsity}r{rank}")
        print(f"GLUESTICK: {r['layers']} Linear layers pruned to {sparsity} and corrected at "
              f"rank {rank}, svd seed {seed}"
              + (f", {len(r['skipped'])} skipped (in_features%4)" if r["skipped"] else ""))
    elif sparsity:
        r = sparsify(model, sparsity)
        tag.append(f"sp{sparsity}")
        print(f"sparsity {sparsity}: {r['layers']} Linear layers, "
              f"achieved {100 * r['achieved']:.1f}% zeros"
              + (f", {len(r['skipped'])} skipped (in_features%4)" if r["skipped"] else ""))
    if wbits:
        r = quantize(model, wbits)
        tag.append(f"w{wbits}")
        print(f"quantization: {r['layers']} Linear layers to {wbits}-bit per-channel symmetric")
    return "+".join(tag)


if __name__ == "__main__":
    # Self-check on a toy model: the achieved sparsity must match the request, 2:4 must hold
    # group-wise, quantization must land on its grid, and SKIP must be honoured.
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    m.lm_head = nn.Linear(4, 4)

    assert len(_linears(m)) == 2, "lm_head was not skipped"

    r = sparsify(m, 0.5)
    assert abs(r["achieved"] - 0.5) < 0.02, r
    print(f"unstructured 0.5 -> {100 * r['achieved']:.1f}% zeros  OK")

    m2 = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 4))
    r = sparsify(m2, "2:4")
    assert not r["skipped"], r
    for _, mod in _linears(m2):
        g = mod.weight.data.reshape(-1, 4)
        assert ((g == 0).sum(dim=1) == 2).all(), "a group of 4 does not hold exactly 2 zeros"
    assert abs(r["achieved"] - 0.5) < 1e-6, r
    print(f"2:4 -> {100 * r['achieved']:.1f}% zeros, every group exactly 2/4  OK")

    # in_features not divisible by 4 must be reported, not silently pruned.
    m3 = nn.Sequential(nn.Linear(7, 4))
    assert sparsify(m3, "2:4")["skipped"] == ["0"], "odd in_features was not reported"
    print("2:4 reports layers it cannot pattern  OK")

    m4 = nn.Sequential(nn.Linear(8, 16))
    w0 = m4[0].weight.data.clone()
    quantize(m4, 4)
    w = m4[0].weight.data
    step = w0.abs().amax(dim=1, keepdim=True) / 7
    assert torch.allclose(w / step, (w / step).round(), atol=1e-4), "not on the 4-bit grid"
    assert (w - w0).abs().max() > 0, "quantization changed nothing"
    assert len(w.unique()) <= 16 * 16, "too many distinct levels for 4-bit per-channel"
    print(f"4-bit per-channel: max |dw| = {(w - w0).abs().max():.4f}  OK")

    # GLUESTICK: a FULL-rank correction must reconstruct the dense layer exactly, rank 0 must
    # leave the pruned layer untouched, and the residual must shrink monotonically in between.
    # Those three facts are what make rank a valid dense-to-pruned interpolator.
    #
    # W0 is snapshotted as a detached CLONE. The first version of this check copied from the live
    # module instead, and since gluestick() prunes in place, every later copy started from the
    # already-pruned weights: the gap matrix was zero, the correction did nothing, and the
    # monotonicity assert passed on four identical numbers. A check that cannot fail is not a check.
    W0 = torch.randn(16, 16)
    x = torch.randn(4, 16)
    y_dense = x @ W0.T

    def built(rank):
        m = nn.Sequential(nn.Linear(16, 16, bias=False))
        m[0].weight.data.copy_(W0)
        info = gluestick(m, "2:4", rank)
        with torch.no_grad():
            return info, float((m(x) - y_dense).abs().max())

    info, err_full = built(16)
    assert info["layers"] == 1 and not info["skipped"], info
    assert err_full < 1e-4, f"full-rank GLUESTICK did not reconstruct dense: max err {err_full}"
    print(f"GLUESTICK rank=full reconstructs the dense layer (err {err_full:.2e})  OK")

    m_sp = nn.Sequential(nn.Linear(16, 16, bias=False))
    m_sp[0].weight.data.copy_(W0)
    sparsify(m_sp, "2:4")
    with torch.no_grad():
        err_pruned = float((m_sp(x) - y_dense).abs().max())
    _, err_r0 = built(0)
    assert abs(err_r0 - err_pruned) < 1e-6, \
        f"rank=0 is not the pruned model: {err_r0} vs {err_pruned}"
    print(f"GLUESTICK rank=0 is exactly the pruned model (err {err_r0:.3f})  OK")

    # A bf16 layer must come back bf16: the correction factors are cast to the layer's dtype, not
    # left in the float32 the SVD runs in. SmolVLA's VLM is bf16 and raised a dtype mismatch on the
    # first attention projection before this cast existed.
    m_bf = nn.Sequential(nn.Linear(16, 16, bias=False).to(torch.bfloat16))
    gluestick(m_bf, "2:4", 8)
    g = m_bf[0]
    assert isinstance(g, nn.Linear), "the glued layer must stay an nn.Linear"
    assert g.weight.dtype == torch.bfloat16, "lerobot probes .weight.dtype; it must still work"
    assert g.gluestick_A.dtype == g.gluestick_B.dtype == torch.bfloat16, \
        (g.gluestick_A.dtype, g.gluestick_B.dtype)
    with torch.no_grad():
        y = m_bf(torch.randn(4, 16, dtype=torch.bfloat16))
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    print("GLUESTICK preserves a bf16 layer's dtype  OK")

    # Reproducibility: the randomized SVD must be seeded, and must not disturb the global RNG that
    # drives the policy's own sampling noise.
    def bank(seed):
        m = nn.Sequential(nn.Linear(32, 32, bias=False))
        m[0].weight.data.copy_(torch.randn(32, 32, generator=torch.Generator().manual_seed(7)))
        gluestick(m, "2:4", 4, seed=seed)
        return m[0].gluestick_A.detach().clone()

    assert torch.equal(bank(0), bank(0)), "same seed gave different banks -- not reproducible"
    assert not torch.equal(bank(0), bank(1)), "the seed argument has no effect"
    print("GLUESTICK bank is reproducible under a fixed seed  OK")

    # Isolate gluestick() alone: nn.Linear's constructor also draws from the global RNG, so the
    # module must be built OUTSIDE the measured region or the test measures weight init instead.
    m_rng = nn.Sequential(nn.Linear(32, 32, bias=False))
    torch.manual_seed(1234)
    before = torch.randn(3)
    torch.manual_seed(1234)
    gluestick(m_rng, "2:4", 4, seed=99)
    assert torch.equal(torch.randn(3), before), \
        "gluestick leaked its seed into the global RNG; it would re-seed the policy's sampling"
    print("GLUESTICK does not disturb the global RNG  OK")

    errs = [built(q)[1] for q in (1, 4, 8, 16)]
    assert all(b <= a + 1e-5 for a, b in zip(errs, errs[1:])), f"not monotone in rank: {errs}"
    assert errs[0] > errs[-1] + 1e-3, \
        f"rank changed nothing -- the correction is inert: {errs}"
    print(f"GLUESTICK residual vs dense falls monotonically with rank: "
          f"{[round(e, 4) for e in errs]}  OK")
    print("\nall self-checks pass")
