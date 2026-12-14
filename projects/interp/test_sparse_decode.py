"""Tests of the sparse decoder (`sparse_decode.py`): the forward and both gradients against `F.embedding_bag` and against a dense float64 computation (the code scattered into an (N, F) matrix and multiplied), on shapes that
are not multiples of the tile, with busy features (more than a chunk of pairs, so the split path runs), and the CPU fallback. The CUDA tests are skipped without CUDA and Triton.

    uv run --with pytest pytest projects/interp/test_sparse_decode.py -q        (pytest is not a project dependency; add -s to print the errors observed)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import sparse_decode as sd
from sparse_decode import sparse_decode, sparse_decode_reference

CUDA = torch.cuda.is_available() and sd.HAVE_TRITON
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
TOL = 1e-5  # relative to the largest entry of the reference: fp32 accumulation of up to a few hundred terms, so the observed errors are ~1e-7


def make_idx(n: int, f: int, k: int, skew: float = 0.0, seed: int = 0) -> torch.Tensor:
    """(n, k) distinct feature ids per row, sampled (Gumbel top-k) with popularity (1 + rank)^-skew: skew 0 is uniform, 1 makes the first features active on most rows."""
    gen = torch.Generator().manual_seed(seed)
    gumbel = -torch.log(-torch.log(torch.rand(n, f, generator=gen).clamp_min(1e-12)))
    return (gumbel - skew * torch.log1p(torch.arange(f, dtype=torch.float32))).topk(k, dim=-1).indices


def make_inputs(n: int, f: int, k: int, d: int, device: str, skew: float = 0.0, zero_frac: float = 0.0, signed: bool = False, seed: int = 0):
    gen = torch.Generator().manual_seed(seed + 1)
    vals = torch.randn(n, k, generator=gen) if signed else torch.rand(n, k, generator=gen) + 0.1
    if zero_frac:
        vals = vals * (torch.rand(n, k, generator=gen) >= zero_frac)
    w = torch.randn(f, d, generator=gen)
    g = torch.randn(n, d, generator=gen)
    return vals.to(device), make_idx(n, f, k, skew, seed).to(device), w.to(device), g.to(device)


def dense64(vals, idx, w, g):
    """out, dvals, dW in float64 by the dense route: scatter the code into (N, F), multiply, backpropagate g."""
    v = vals.detach().double().cpu().requires_grad_()
    w64 = w.detach().double().cpu().requires_grad_()
    code = torch.zeros(len(v), len(w64), dtype=torch.float64).scatter_add(1, idx.cpu().long(), v)
    out = code @ w64
    out.backward(g.double().cpu())
    return out.detach(), v.grad, w64.grad


def rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    """max |a - ref| / max |ref|, in float64 on the CPU."""
    a, ref = a.detach().double().cpu(), ref.detach().double().cpu()
    return ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def run(fn, vals, idx, w, g):
    """(out, dvals, dW) of `fn(vals, idx, w)` for the upstream gradient g."""
    v, w_ = vals.clone().requires_grad_(), w.clone().requires_grad_()
    out = fn(v, idx, w_)
    out.backward(g)
    return out.detach(), v.grad, w_.grad


# (N, F, k, D, skew): odd N, k = 1, D and F that are not multiples of the 256-column slice or of anything, a feature table smaller than a block, D spanning several slices,
# and tables where every feature has more than a chunk (256) of pairs (F = 8) or the busy ones do (skew), so the split path runs
SHAPES = [(1, 10, 1, 5, 0.0), (7, 37, 4, 70, 0.0), (255, 100, 7, 129, 0.5), (1000, 512, 32, 300, 0.0), (1000, 512, 32, 768, 1.0), (257, 64, 16, 1536, 1.0), (1000, 8, 4, 100, 0.0), (33, 2048, 32, 768, 0.0), (1000, 96, 6, 513, 1.5)]


@needs_cuda
@pytest.mark.parametrize("n,f,k,d,skew", SHAPES)
def test_matches_embedding_bag_and_float64(n, f, k, d, skew):
    vals, idx, w, g = make_inputs(n, f, k, d, "cuda", skew)
    out, dv, dw = run(sparse_decode, vals, idx, w, g)
    out_r, dv_r, dw_r = run(sparse_decode_reference, vals, idx, w, g)
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    errs = {"fwd/ref": rel(out, out_r), "dvals/ref": rel(dv, dv_r), "dW/ref": rel(dw, dw_r), "fwd/f64": rel(out, out64), "dvals/f64": rel(dv, dv64), "dW/f64": rel(dw, dw64), "ref/f64 (fwd, dvals, dW)": max(rel(out_r, out64), rel(dv_r, dv64), rel(dw_r, dw64))}
    print(f"\nN={n} F={f} k={k} D={d} skew={skew}: " + "  ".join(f"{name} {e:.1e}" for name, e in errs.items()))
    assert all(e < TOL for e in errs.values()), errs
    assert out.dtype == dv.dtype == dw.dtype == torch.float32 and out.shape == (n, d) and dv.shape == (n, k) and dw.shape == (f, d)


@needs_cuda
@pytest.mark.parametrize("chunk", [4, 16, 64])
def test_small_chunks_split_every_feature(chunk):
    """Chunks of a few pairs: nearly every feature is split, over several chunks, so the workspace and the finishing kernel carry the result."""
    vals, idx, w, g = make_inputs(500, 40, 8, 300, "cuda", skew=0.7)
    dv, dw = sd._launch_backward(g, vals, idx, w, True, True, (4, 256, 1, chunk))
    _, dv64, dw64 = dense64(vals, idx, w, g)
    assert rel(dv, dv64) < TOL and rel(dw, dw64) < TOL, (rel(dv, dv64), rel(dw, dw64))


@needs_cuda
@pytest.mark.parametrize("tile", [(1, 256, 1, 256), (8, 128, 4, 64), (2, 512, 2, 128)])
def test_tile_shapes_agree(tile):
    """Other tile shapes (rows per step, columns per slice, warps, chunk) give the same gradients; so do other forward tiles."""
    vals, idx, w, g = make_inputs(300, 64, 8, 640, "cuda", skew=1.0)
    _, dv64, dw64 = dense64(vals, idx, w, g)
    dv, dw = sd._launch_backward(g, vals, idx, w, True, True, tile)
    assert rel(dv, dv64) < TOL and rel(dw, dw64) < TOL
    out64 = dense64(vals, idx, w, g)[0]
    assert rel(sd._launch_forward(vals, idx, w, (4, tile[1], tile[2])), out64) < TOL


@needs_cuda
def test_bf16_vals_gradient_dtype():
    """bf16 `vals` (training under autocast with an fp32 table): the output is that of the bf16-rounded values, and the gradient of vals comes back in bf16 (the fp32 gradient rounded)."""
    vals, idx, w, g = make_inputs(257, 200, 16, 192, "cuda", skew=0.5)
    vb = vals.bfloat16().requires_grad_()
    w_ = w.clone().requires_grad_()
    out = sparse_decode(vb, idx, w_)
    out.backward(g)
    assert out.dtype == torch.float32 and vb.grad.dtype == torch.bfloat16 and w_.grad.dtype == torch.float32
    out32, dv32, dw32 = run(sparse_decode, vb.detach().float(), idx, w, g)
    assert torch.equal(out, out32) and torch.equal(vb.grad, dv32.bfloat16()) and torch.equal(w_.grad, dw32)


@needs_cuda
def test_deterministic():
    """Two runs give identical bits (the sorted segmented reduction has no atomics), including the split features."""
    vals, idx, w, g = make_inputs(1000, 64, 32, 520, "cuda", skew=1.2)
    a = run(sparse_decode, vals, idx, w, g)
    b = run(sparse_decode, vals, idx, w, g)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@needs_cuda
def test_zero_values_and_skip_zero_grad():
    """A code with many exact zeros: the forward is unchanged (zero pairs load nothing); `skip_zero_grad` (zero pairs left out of the sort) gives the same dW up to the order of the sum and zeroes dvals where vals is 0, the rest equal."""
    vals, idx, w, g = make_inputs(400, 300, 32, 200, "cuda", skew=0.5, zero_frac=0.7)
    out, dv, dw = run(sparse_decode, vals, idx, w, g)
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    assert rel(out, out64) < TOL and rel(dv, dv64) < TOL and rel(dw, dw64) < TOL
    out_s, dv_s, dw_s = run(lambda v, i, w_: sparse_decode(v, i, w_, skip_zero_grad=True), vals, idx, w, g)
    zero = vals == 0
    assert torch.equal(out_s, out) and rel(dw_s, dw) < 1e-6 and (dv_s[zero] == 0).all() and torch.equal(dv_s[~zero], dv[~zero])
    all_zero = torch.zeros_like(vals)  # an all-zero code: zero output, zero dW
    out0, _, dw0 = run(sparse_decode, all_zero, idx, w, g)
    assert (out0 == 0).all() and (dw0 == 0).all()


@needs_cuda
def test_only_one_gradient_needed():
    """vals without grad (a frozen code) or W without grad: the other gradient is right and the missing one is None."""
    vals, idx, w, g = make_inputs(300, 128, 8, 260, "cuda", skew=0.8)
    _, dv64, dw64 = dense64(vals, idx, w, g)
    w_ = w.clone().requires_grad_()
    sparse_decode(vals, idx, w_).backward(g)
    assert rel(w_.grad, dw64) < TOL
    v = vals.clone().requires_grad_()
    sparse_decode(v, idx, w).backward(g)
    assert rel(v.grad, dv64) < TOL
    with torch.no_grad():
        out = sparse_decode(vals, idx, w)
    assert not out.requires_grad and rel(out, dense64(vals, idx, w, g)[0]) < TOL


@needs_cuda
def test_integer_index_dtypes_and_signed_values():
    vals, idx, w, g = make_inputs(129, 90, 5, 100, "cuda", signed=True)
    ref = run(sparse_decode, vals, idx, w, g)
    got = run(sparse_decode, vals, idx.int(), w, g)
    assert all(torch.equal(x, y) for x, y in zip(ref, got))
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    assert rel(ref[0], out64) < TOL and rel(ref[1], dv64) < TOL and rel(ref[2], dw64) < TOL


@needs_cuda
def test_repeated_index_in_a_row():
    """Indices are expected distinct, but a repeated one is summed twice (forward and both gradients), as embedding_bag does."""
    vals, idx, w, g = make_inputs(50, 12, 6, 40, "cuda")
    idx[:, 1] = idx[:, 0]
    out, dv, dw = run(sparse_decode, vals, idx, w, g)
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    assert rel(out, out64) < TOL and rel(dv, dv64) < TOL and rel(dw, dw64) < TOL


@needs_cuda
@pytest.mark.parametrize("f", [4097, 40000])
def test_many_features(f):
    """A table with more features than the plan kernel's block (4096), and more than int16 keys hold (32768): the int32 sort path."""
    vals, idx, w, g = make_inputs(64, f, 8, 16, "cuda", skew=0.3)
    out, dv, dw = run(sparse_decode, vals, idx, w, g)
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    assert rel(out, out64) < TOL and rel(dv, dv64) < TOL and rel(dw, dw64) < TOL


@needs_cuda
def test_empty_batch():
    w = torch.randn(10, 20, device="cuda", requires_grad=True)
    vals = torch.zeros(0, 4, device="cuda", requires_grad=True)
    out = sparse_decode(vals, torch.zeros(0, 4, dtype=torch.long, device="cuda"), w)
    out.sum().backward()
    assert out.shape == (0, 20) and vals.grad.shape == (0, 4) and (w.grad == 0).all()


@needs_cuda
def test_bf16_gathers_are_close():
    """The optional bf16 gathers (forward rows, backward gradient rows): errors of a bf16 rounding (~2^-9 per entry), averaged down by the sum; the default path is exact to fp32."""
    vals, idx, w, g = make_inputs(1000, 512, 32, 768, "cuda", skew=0.5)
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    out, dv, dw = run(lambda v, i, w_: sparse_decode(v, i, w_, gather_bf16=True, grad_bf16=True), vals, idx, w, g)
    errs = (rel(out, out64), rel(dv, dv64), rel(dw, dw64))
    print(f"\nbf16 gathers: fwd {errs[0]:.1e}  dvals {errs[1]:.1e}  dW {errs[2]:.1e}  (fp32 path ~1e-7)")
    assert all(1e-6 < e < 1e-2 for e in errs), errs


@needs_cuda
def test_realistic_shape_against_embedding_bag():
    """N, F, k of a CLT layer step (at D = 1536) with busy features, against embedding_bag."""
    vals, idx, w, g = make_inputs(2048, 4096, 32, 1536, "cuda", skew=0.8)
    got, ref = run(sparse_decode, vals, idx, w, g), run(sparse_decode_reference, vals, idx, w, g)
    errs = [rel(a, b) for a, b in zip(got, ref)]
    print(f"\nN=2048 F=4096 k=32 D=1536 vs embedding_bag: fwd {errs[0]:.1e}  dvals {errs[1]:.1e}  dW {errs[2]:.1e}")
    assert max(errs) < TOL, errs


@needs_cuda
def test_fallback_without_triton(monkeypatch):
    monkeypatch.setattr(sd, "HAVE_TRITON", False)
    vals, idx, w, g = make_inputs(50, 30, 4, 20, "cuda")
    got, ref = run(sparse_decode, vals, idx, w, g), run(sparse_decode_reference, vals, idx, w, g)
    assert all(torch.equal(a, b) for a, b in zip(got, ref))


def test_cpu_fallback():
    """On the CPU `sparse_decode` is `sparse_decode_reference` (embedding_bag), differentiable, and matches the dense float64 computation; bf16 vals work too."""
    vals, idx, w, g = make_inputs(120, 50, 6, 33, "cpu", skew=0.5)
    got, ref = run(sparse_decode, vals, idx, w, g), run(sparse_decode_reference, vals, idx, w, g)
    assert all(torch.equal(a, b) for a, b in zip(got, ref))
    out64, dv64, dw64 = dense64(vals, idx, w, g)
    assert rel(got[0], out64) < TOL and rel(got[1], dv64) < TOL and rel(got[2], dw64) < TOL
    vb = vals.bfloat16().requires_grad_()
    out = sparse_decode(vb, idx, w)
    out.backward(g)
    assert out.dtype == torch.float32 and vb.grad.dtype == torch.bfloat16
    assert torch.allclose(out, F.embedding_bag(idx, w, per_sample_weights=vb.detach().float(), mode="sum"))


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        sparse_decode(torch.zeros(3, 4), torch.zeros(3, 5, dtype=torch.long), torch.zeros(10, 2))
    with pytest.raises(ValueError):
        sparse_decode(torch.zeros(3, 4), torch.zeros(3, 4, dtype=torch.long), torch.zeros(10))


def test_import_has_no_cuda_requirement():
    """The module imports (and the reference works) on a machine with no GPU: HAVE_TRITON only says whether the kernels exist."""
    assert isinstance(sd.HAVE_TRITON, bool)
    out = sparse_decode_reference(torch.ones(2, 3), torch.tensor([[0, 1, 2], [2, 3, 4]]), torch.arange(10.0).reshape(5, 2))
    assert out.tolist() == [[6.0, 9.0], [18.0, 21.0]]
