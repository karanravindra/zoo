"""Tests for `sparse_encode.topk_encode` against its dense autograd reference.

    uv run --with pytest pytest projects/interp/test_sparse_encode.py -q          (or: uv run python projects/interp/test_sparse_encode.py)

The CUDA tests (the Triton kernels) are skipped without CUDA. The outputs of the k largest are unordered, so the losses are built from a dense random
weight per (token, feature) gathered at the returned indices: the gradient then does not depend on which order an implementation returns them in.
`python projects/interp/test_sparse_encode.py -v` prints the worst errors seen (`ERRORS`) at the end.
"""

import unittest
import unittest.mock

import torch

import sparse_encode as se

CUDA = torch.cuda.is_available() and se.HAS_TRITON
ERRORS: dict[str, float] = {}


def note(name: str, value: float) -> None:
    ERRORS[name] = max(ERRORS.get(name, 0.0), value)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| relative to the largest magnitude in b."""
    return ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()


def make(N, d, F, k, k_aux, dead_frac, dtype=torch.float32, seed=0, device="cuda", bias_scale=0.2, hot=0, hot_dead=0):
    """Random problem. `hot` features get a big bias (every token selects them: long runs for the weight-gradient kernel); `hot_dead` of them are also
    dead, so they are in both the top-k set and the aux set."""
    g = torch.Generator(device=device).manual_seed(seed)
    h = torch.randn(N, d, device=device, generator=g).to(dtype)
    W = (torch.randn(d, F, device=device, generator=g) / d**0.5).to(dtype)
    b = (torch.randn(F, device=device, generator=g) * bias_scale).to(dtype)
    if hot:
        b[:hot] = 3.0
    dead = None
    if k_aux > 0:
        dead = torch.rand(F, device=device, generator=g) < dead_frac
        dead[:hot_dead] = True
    A = torch.randn(N, F, device=device, generator=g)  # a weight per (token, feature): the loss does not depend on the output order
    B = torch.randn(N, F, device=device, generator=g)
    return h, W, b, dead, A, B


def run(fn, h, W, b, dead, k, k_aux, A, B, req_h=False, autocast=False, **kw):
    """Forward + backward of `fn` with the loss sum(vals * A[idx]) + sum(aux_vals * B[aux_idx]). Returns the outputs and the gradients."""
    h, W, b = h.clone().requires_grad_(req_h), W.clone().requires_grad_(True), b.clone().requires_grad_(True)
    with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        vals, idx, av, ai = fn(h, W, b, k, dead, k_aux, **kw)
    loss = (vals.float() * A.gather(1, idx)).sum() + (av.float() * B.gather(1, ai)).sum()
    loss.backward()
    return dict(vals=vals.detach(), idx=idx, av=av.detach(), ai=ai, dW=W.grad, db=b.grad, dh=h.grad if req_h else None, loss=loss.item())


def check_selection(test, vals, idx, r, k):
    """vals/idx are a valid top-k of the dense rows r (N, F): the right values, the right indices (except among equal values), one per feature."""
    test.assertEqual(vals.shape, (r.shape[0], k))
    test.assertEqual(idx.dtype, torch.int64)
    test.assertTrue(torch.equal(r.gather(1, idx), vals), "values do not belong to their indices")
    test.assertTrue((idx.sort(-1).values.diff(dim=-1) > 0).all(), "an index is repeated within a row")
    ref_vals, ref_idx = r.topk(k, dim=-1, sorted=False)
    test.assertTrue(torch.equal(vals.sort(-1).values, ref_vals.sort(-1).values), "the multiset of values differs")
    floor = ref_vals.min(-1, keepdim=True).values  # entries above the k-th value must be the same indices; ties at it may differ
    mine, theirs = torch.zeros_like(r, dtype=torch.bool), torch.zeros_like(r, dtype=torch.bool)
    mine.scatter_(1, idx, vals > floor)
    theirs.scatter_(1, ref_idx, ref_vals > floor)
    test.assertTrue(torch.equal(mine, theirs), "the indices above the k-th value differ")


def compare(test, N, d, F, k, k_aux, dead_frac, tol, dtype=torch.float32, autocast=False, req_h=False, tag="", **kw):
    h, W, b, dead, A, B = make(N, d, F, k, k_aux, dead_frac, dtype=dtype, **kw)
    ref = run(se.topk_encode_reference, h, W, b, dead, k, k_aux, A, B, req_h, autocast)
    out = run(se.topk_encode, h, W, b, dead, k, k_aux, A, B, req_h, autocast)
    test.assertEqual(out["vals"].dtype, ref["vals"].dtype)
    test.assertEqual(out["av"].shape, ref["av"].shape)
    with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        r = torch.relu(h @ W + b)
    check_selection(test, out["vals"], out["idx"], r, k)
    if k_aux > 0:
        check_selection(test, out["av"], out["ai"], r.masked_fill(~dead, 0), min(k_aux, F))
    for name in ("dW", "db") + (("dh",) if req_h else ()):
        err = rel(out[name], ref[name])
        note(f"{tag or 'case'} {name}", err)
        test.assertLess(err, tol, f"{name}: relative error {err:.2e} for N={N} d={d} F={F} k={k} k_aux={k_aux} dtype={dtype} autocast={autocast}")
        test.assertEqual(out[name].dtype, ref[name].dtype)
    return out, ref


class CpuFallback(unittest.TestCase):
    def test_cpu_falls_back_to_the_reference(self):
        h, W, b, dead, A, B = make(20, 8, 40, 5, 7, 0.3, device="cpu")
        ref = run_cpu(se.topk_encode_reference, h, W, b, dead, 5, 7, A, B)
        out = run_cpu(se.topk_encode, h, W, b, dead, 5, 7, A, B)
        for name in ("vals", "idx", "av", "ai", "dW", "db", "dh"):
            self.assertTrue(torch.equal(out[name], ref[name]), name)
        self.assertEqual(out["av"].shape, (20, 7))

    def test_no_aux_set_without_dead_or_k_aux(self):
        h, W, b, dead, A, B = make(6, 8, 40, 5, 7, 0.3, device="cpu")
        for d_, ka in ((None, 7), (dead, 0)):
            vals, idx, av, ai = se.topk_encode(h, W, b, 5, d_, ka)
            self.assertEqual((av.shape, ai.shape, ai.dtype), ((6, 0), (6, 0), torch.int64))
            self.assertEqual(vals.shape, (6, 5))

    def test_reference_is_the_definition(self):
        h, W, b, dead, _, _ = make(9, 8, 40, 5, 7, 0.3, device="cpu")
        vals, idx, av, ai = se.topk_encode_reference(h, W, b, 5, dead, 7)
        r = torch.relu(h @ W + b)
        self.assertTrue(torch.equal(vals.sort(-1).values, r.topk(5, dim=-1).values.sort(-1).values))
        self.assertTrue(torch.equal(av.sort(-1).values, r.masked_fill(~dead, 0).topk(7, dim=-1).values.sort(-1).values))

    def test_argument_checks(self):
        h, W, b, dead, _, _ = make(4, 8, 16, 3, 0, 0.0, device="cpu")
        with self.assertRaises(ValueError):
            se.topk_encode(h, W, b, 17)
        with self.assertRaises(ValueError):
            se.topk_encode(h, W[:, :10], b, 3)
        with self.assertRaises(ValueError):
            se.topk_encode(h, W, b, 3, torch.zeros(10, dtype=torch.bool), 2)


def run_cpu(fn, h, W, b, dead, k, k_aux, A, B):
    h, W, b = h.clone().requires_grad_(True), W.clone().requires_grad_(True), b.clone().requires_grad_(True)
    vals, idx, av, ai = fn(h, W, b, k, dead, k_aux)
    ((vals * A.gather(1, idx)).sum() + (av * B.gather(1, ai)).sum()).backward()
    return dict(vals=vals.detach(), idx=idx, av=av.detach(), ai=ai, dW=W.grad, db=b.grad, dh=h.grad)


class Backward:
    """Pins the weight-gradient path for a test class: RATIO 0 is always the sparse kernels, a huge ratio always the dense (N, F) matrix. The `*Dense`
    subclasses below rerun a class's tests through the dense path."""

    RATIO = 0

    def setUp(self):
        self.addCleanup(setattr, se, "DENSE_BACKWARD_RATIO", se.DENSE_BACKWARD_RATIO)
        se.DENSE_BACKWARD_RATIO = self.RATIO
        super().setUp()


@unittest.skipUnless(CUDA, "needs CUDA and Triton")
class CudaFloat32(Backward, unittest.TestCase):
    """fp32 with exact (non-TF32) matmuls: the sparse backward must agree with the dense one to fp32 rounding."""

    def setUp(self):
        super().setUp()
        torch.set_float32_matmul_precision("highest")

    def test_shapes_odd_sizes_and_k1(self):
        for N, d, F, k, k_aux in [(1, 16, 64, 1, 0), (7, 24, 100, 5, 8), (255, 32, 512, 1, 16), (255, 32, 1000, 32, 100), (33, 16, 64, 64, 80), (64, 16, 130, 7, 300)]:
            with self.subTest(N=N, d=d, F=F, k=k, k_aux=k_aux):
                compare(self, N, d, F, k, k_aux, 0.3, 1e-5, req_h=True, tag="odd shapes")

    def test_feature_widths_of_the_target_sizes(self):
        for F in (512, 2048, 4096, 8192):
            with self.subTest(F=F):
                compare(self, 1000, 96, F, 32, 256, 0.1, 1e-5, req_h=True, tag="widths")

    def test_without_aux(self):
        compare(self, 600, 48, 1024, 32, 0, 0.0, 1e-5, req_h=True, tag="no aux")

    def test_no_dead_features_and_all_dead_features(self):
        for frac in (0.0, 1.0):
            with self.subTest(dead=frac):
                compare(self, 300, 32, 256, 16, 40, frac, 1e-5, req_h=True, tag="dead fraction extremes")

    def test_fewer_dead_features_than_k_aux(self):
        n_dead = int(make(200, 32, 512, 16, 64, 0.02)[3].sum())
        self.assertTrue(0 < n_dead < 64)
        out, _ = compare(self, 200, 32, 512, 16, 64, 0.02, 1e-5, req_h=True, tag="few dead")  # about 10 dead features, 64 aux slots
        self.assertTrue((out["av"] > 0).sum(-1).max() <= n_dead)

    def test_dead_given_with_no_dead_feature_counts_as_zero_aux_gradient(self):
        h, W, b, dead, A, B = make(100, 16, 128, 8, 10, 0.0)
        self.assertEqual(int(dead.sum()), 0)
        out = run(se.topk_encode, h, W, b, dead, 8, 10, A, B, n_dead=0)
        self.assertEqual(out["av"].shape, (100, 10))
        self.assertTrue((out["av"] == 0).all())
        base = run(se.topk_encode, h, W, b, None, 8, 0, A, B)
        self.assertTrue(torch.equal(out["dW"], base["dW"]))

    def test_features_in_both_sets_add_up(self):
        out, _ = compare(self, 400, 32, 256, 16, 32, 0.1, 1e-5, req_h=True, hot=12, hot_dead=12, tag="both sets")
        both = torch.zeros(400, 256, dtype=torch.bool, device="cuda")
        both.scatter_(1, out["idx"], True)
        both_aux = torch.zeros_like(both)
        both_aux.scatter_(1, out["ai"], out["av"] > 0)
        self.assertGreater((both & both_aux).sum().item(), 1000)  # the overlap really happens

    def test_dense_features_split_into_chunks(self):
        old = se.CHUNK
        try:
            for chunk in (7, 64, old):
                se.CHUNK = chunk
                with self.subTest(chunk=chunk):
                    compare(self, 700, 40, 300, 12, 24, 0.1, 1e-5, hot=6, hot_dead=2, req_h=False, tag="chunked runs")
        finally:
            se.CHUNK = old

    def test_the_target_shape(self):
        compare(self, 8160, 768, 4096, 32, 256, 0.1, 1e-5, req_h=False, tag="target shape")

    def test_expanded_upstream_gradients(self):
        """A loss such as `vals.sum(-1)` hands the backward a stride-0 (expanded) gradient, not a contiguous (N, k) one (when two paths lead to a tensor
        autograd adds their gradients, which makes it contiguous again, so each output gets a single path here)."""
        N, k, ka = 300, 8, 24
        h, W, b, dead, _, _ = make(N, 32, 700, k, ka, 0.2)
        c1, c2 = torch.randn(N, device="cuda"), torch.randn(N, device="cuda")
        losses = {"per-token sums": lambda v, a: (v.sum(-1) * c1).sum() + (a.sum(-1) * c2).sum(), "plain sums": lambda v, a: v.sum() + 0.5 * a.sum()}
        for lname, loss_fn in losses.items():
            grads = {}
            for name, fn in (("ref", se.topk_encode_reference), ("mine", se.topk_encode)):
                h_, W_, b_ = h.clone().requires_grad_(True), W.clone().requires_grad_(True), b.clone().requires_grad_(True)
                vals, idx, av, ai = fn(h_, W_, b_, k, dead, ka)
                loss_fn(vals, av).backward()
                grads[name] = (W_.grad, b_.grad, h_.grad)
            for mine, ref, name in zip(grads["mine"], grads["ref"], ("dW", "db", "dh")):
                note(f"expanded gradient {name}", rel(mine, ref))
                self.assertLess(rel(mine, ref), 1e-5, f"{lname}: {name}")

    def test_n_dead_given_or_read_from_the_device(self):
        h, W, b, dead, A, B = make(300, 32, 256, 8, 20, 0.2)
        a = run(se.topk_encode, h, W, b, dead, 8, 20, A, B)
        c = run(se.topk_encode, h, W, b, dead, 8, 20, A, B, n_dead=int(dead.sum()))
        self.assertTrue(torch.equal(a["dW"], c["dW"]))

    def test_deterministic(self):
        for chunk in (se.CHUNK, 16):
            old = se.CHUNK
            se.CHUNK = chunk
            try:
                h, W, b, dead, A, B = make(2000, 64, 512, 16, 64, 0.1, hot=4, hot_dead=2)
                first = run(se.topk_encode, h, W, b, dead, 16, 64, A, B, req_h=True)
                for _ in range(3):
                    again = run(se.topk_encode, h, W, b, dead, 16, 64, A, B, req_h=True)
                    for name in ("vals", "idx", "av", "ai", "dW", "db", "dh"):
                        self.assertTrue(torch.equal(first[name], again[name]), f"{name} changed between runs (chunk {chunk})")
            finally:
                se.CHUNK = old

    def test_input_gradient_is_optional(self):
        h, W, b, dead, A, B = make(50, 16, 64, 4, 8, 0.2)
        out = run(se.topk_encode, h, W, b, dead, 4, 8, A, B, req_h=False)
        self.assertIsNone(out["dh"])
        self.assertIsNotNone(out["dW"])

    def test_only_vals_used(self):
        """A loss that ignores the aux outputs: their gradients are None and only the primary set contributes."""
        h, W, b, dead, A, B = make(120, 16, 128, 6, 12, 0.2)
        grads = []
        for fn in (se.topk_encode_reference, se.topk_encode):
            W_, b_ = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
            vals, idx, av, ai = fn(h, W_, b_, 6, dead, 12)
            (vals * A.gather(1, idx)).sum().backward()
            grads.append((W_.grad, b_.grad))
        self.assertLess(rel(grads[1][0], grads[0][0]), 1e-5)
        self.assertLess(rel(grads[1][1], grads[0][1]), 1e-5)

    def test_only_aux_used(self):
        h, W, b, dead, A, B = make(120, 16, 128, 6, 12, 0.2)
        grads = []
        for fn in (se.topk_encode_reference, se.topk_encode):
            W_, b_ = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
            vals, idx, av, ai = fn(h, W_, b_, 6, dead, 12)
            (av * B.gather(1, ai)).sum().backward()
            grads.append((W_.grad, b_.grad))
        self.assertLess(rel(grads[1][0], grads[0][0]), 1e-5)
        self.assertLess(rel(grads[1][1], grads[0][1]), 1e-5)

    def test_strided_inputs(self):
        h, W, b, dead, A, B = make(64, 32, 128, 4, 8, 0.2)
        wide = torch.randn(64, 80, device="cuda")
        wide[:, :32] = h
        h_rows = wide[:, :32]  # row stride 80
        h_t = h.t().contiguous().t()  # column-major
        ref = run(se.topk_encode_reference, h, W, b, dead, 4, 8, A, B, req_h=True)
        for name, hh in (("row stride", h_rows), ("column-major", h_t)):
            out = run(se.topk_encode, hh, W, b, dead, 4, 8, A, B, req_h=True)
            self.assertLess(rel(out["dW"], ref["dW"]), 1e-5, name)
            self.assertLess(rel(out["dh"], ref["dh"]), 1e-5, name)

    def test_the_torch_path_for_rows_too_wide_for_the_kernel(self):
        old = se.MAX_SELECT_F
        se.MAX_SELECT_F = 64
        try:
            compare(self, 100, 16, 200, 8, 16, 0.2, 1e-5, req_h=True, tag="torch select path")
        finally:
            se.MAX_SELECT_F = old

    def test_empty_batch(self):
        h, W, b, dead, A, B = make(0, 16, 64, 4, 8, 0.2)
        h, W, b = h.requires_grad_(True), W.requires_grad_(True), b.requires_grad_(True)
        vals, idx, av, ai = se.topk_encode(h, W, b, 4, dead, 8)
        self.assertEqual((vals.shape, av.shape), ((0, 4), (0, 8)))
        (vals.sum() + av.sum()).backward()
        self.assertEqual(float(W.grad.abs().sum()), 0.0)

    def test_nan_is_the_largest_value_as_in_torch(self):
        h, W, b, dead, A, B = make(8, 16, 64, 3, 0, 0.0)
        b = b.clone()
        b[5] = float("nan")
        vals, idx, _, _ = se.topk_encode(h, W, b, 3)
        self.assertTrue((idx == 5).any(-1).all())
        self.assertTrue(torch.isnan(vals[idx == 5]).all())

    def test_no_grad_and_inference_mode(self):
        h, W, b, dead, A, B = make(100, 16, 128, 6, 12, 0.2)
        ref = se.topk_encode_reference(h, W, b, 6, dead, 12)
        with torch.no_grad():
            out = se.topk_encode(h, W, b, 6, dead, 12)
        with torch.inference_mode():
            out2 = se.topk_encode(h, W, b, 6, dead, 12)
        for o in (out, out2):
            self.assertTrue(torch.equal(o[0].sort(-1).values, ref[0].sort(-1).values))
            self.assertTrue(torch.equal(o[2].sort(-1).values, ref[2].sort(-1).values))

    def test_saves_nothing_of_size_n_by_f(self):
        N, F = 2048, 2048
        h, W, b, dead, A, B = make(N, 64, F, 16, 64, 0.1)
        W, b = W.requires_grad_(True), b.requires_grad_(True)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        vals, idx, av, ai = se.topk_encode(h, W, b, 16, dead, 64)
        held = torch.cuda.memory_allocated() - before
        self.assertLess(held, N * F * 4 // 4, f"the graph holds {held / 1e6:.1f} MB (an (N, F) tensor is {N * F * 4 / 1e6:.1f} MB)")


@unittest.skipUnless(CUDA, "needs CUDA and Triton")
class CudaTF32(Backward, unittest.TestCase):
    """The user's global setting: fp32 matmuls on TF32 tensor cores. The dense reference's backward GEMM rounds its inputs to TF32 (about 1e-3), ours is
    exact fp32 for the top-k set, so they agree to about that."""

    def setUp(self):
        super().setUp()
        torch.set_float32_matmul_precision("high")

    def tearDown(self):
        torch.set_float32_matmul_precision("highest")

    def test_target_shape(self):
        compare(self, 8160, 768, 4096, 32, 256, 0.1, 3e-3, req_h=False, tag="tf32 target shape")

    def test_smaller_widths(self):
        for F in (512, 2048):
            with self.subTest(F=F):
                compare(self, 2000, 128, F, 32, 128, 0.1, 3e-3, req_h=True, tag="tf32 widths")

    def test_error_against_float64(self):
        """Ours against the exact gradient (float64, the same selection): at least as accurate as the dense autograd."""
        N, d, F, k, k_aux = 2000, 128, 1024, 16, 64
        h, W, b, dead, A, B = make(N, d, F, k, k_aux, 0.1)
        out = run(se.topk_encode, h, W, b, dead, k, k_aux, A, B)
        ref = run(se.topk_encode_reference, h, W, b, dead, k, k_aux, A, B)
        G = torch.zeros(N, F, device="cuda", dtype=torch.float64)
        G.scatter_add_(1, out["idx"], (A.gather(1, out["idx"]) * (out["vals"] > 0)).double())
        G.scatter_add_(1, out["ai"], (B.gather(1, out["ai"]) * (out["av"] > 0)).double())
        exact = h.double().t() @ G
        mine, theirs = rel(out["dW"], exact), rel(ref["dW"], exact)
        note("tf32 dW vs float64 (mine)", mine)
        note("tf32 dW vs float64 (dense autograd)", theirs)
        self.assertLess(mine, 1e-3)
        self.assertLessEqual(mine, theirs * 1.5)


@unittest.skipUnless(CUDA, "needs CUDA and Triton")
class CudaLowPrecision(Backward, unittest.TestCase):
    def setUp(self):
        super().setUp()
        torch.set_float32_matmul_precision("highest")

    def test_bf16_autocast_with_fp32_parameters(self):
        """The trainer's `bf16-mixed`: the product is bf16, `pre` and `vals` fp32, gradients in the parameters' dtype. Same GEMM call, so the forward
        values are bit-identical to the reference; the reference's backward GEMM runs in bf16, ours in fp32, so the gradients agree to bf16 rounding."""
        for F in (512, 4096):
            with self.subTest(F=F):
                out, ref = compare(self, 3000, 128, F, 32, 128, 0.1, 5e-2, autocast=True, req_h=True, bias_scale=1.0, tag="autocast")
                self.assertEqual(out["vals"].dtype, torch.float32)
                self.assertEqual(out["dW"].dtype, torch.float32)
                self.assertTrue(torch.equal(out["vals"].sort(-1).values, ref["vals"].sort(-1).values))
                self.assertTrue(torch.equal(out["av"].sort(-1).values, ref["av"].sort(-1).values))

    def test_autocast_gradient_against_exact(self):
        N, d, F, k, k_aux = 2000, 128, 1024, 16, 64
        h, W, b, dead, A, B = make(N, d, F, k, k_aux, 0.1, bias_scale=1.0)
        out = run(se.topk_encode, h, W, b, dead, k, k_aux, A, B, autocast=True)
        G = torch.zeros(N, F, device="cuda", dtype=torch.float64)
        G.scatter_add_(1, out["idx"], (A.gather(1, out["idx"]) * (out["vals"] > 0)).double())
        G.scatter_add_(1, out["ai"], (B.gather(1, out["ai"]) * (out["av"] > 0)).double())
        err = rel(out["dW"], h.double().t() @ G)
        note("autocast dW vs float64 (mine)", err)
        self.assertLess(err, 1e-5)  # the backward does not round to bf16

    def test_bf16_tensors_without_autocast(self):
        out, ref = compare(self, 500, 64, 512, 16, 32, 0.1, 6e-2, dtype=torch.bfloat16, req_h=True, tag="bf16 tensors")
        self.assertEqual(out["vals"].dtype, torch.bfloat16)
        self.assertEqual(out["dW"].dtype, torch.bfloat16)
        self.assertEqual(out["dh"].dtype, torch.bfloat16)

    def test_fp16_tensors(self):
        out, ref = compare(self, 300, 64, 512, 16, 32, 0.1, 6e-2, dtype=torch.float16, req_h=True, tag="fp16 tensors")
        self.assertEqual(out["vals"].dtype, torch.float16)

    def test_bf16_autocast_with_zero_bias_has_ties_but_a_valid_selection(self):
        h, W, b, dead, A, B = make(400, 64, 512, 16, 32, 0.1, bias_scale=0.0)
        out = run(se.topk_encode, h, W, b, dead, 16, 32, A, B, autocast=True)
        with torch.autocast("cuda", torch.bfloat16):
            r = torch.relu(h @ W + b)
        check_selection(self, out["vals"], out["idx"], r, 16)
        check_selection(self, out["av"], out["ai"], r.masked_fill(~dead, 0), 32)


class CudaFloat32Dense(CudaFloat32):
    RATIO = 10**9


class CudaTF32Dense(CudaTF32):
    RATIO = 10**9


class CudaLowPrecisionDense(CudaLowPrecision):
    RATIO = 10**9


@unittest.skipUnless(CUDA, "needs CUDA and Triton")
class CudaBackwardChoice(unittest.TestCase):
    def test_default_rule_uses_the_dense_matrix_for_narrow_features_only(self):
        torch.set_float32_matmul_precision("highest")
        for F, k, dense in ((512, 32, True), (700, 32, True), (1024, 32, False), (4096, 32, False), (4096, 256, True)):
            with self.subTest(F=F, k=k):
                h, W, b, dead, A, B = make(64, 16, F, k, 0, 0.0)
                with unittest.mock.patch.object(se, "_dense_weight_grads", wraps=se._dense_weight_grads) as d, \
                        unittest.mock.patch.object(se, "_weight_grads", wraps=se._weight_grads) as sp:
                    run(se.topk_encode, h, W, b, None, k, 0, A, B)
                self.assertEqual((d.call_count, sp.call_count), (1, 0) if dense else (0, 1))

    def test_both_paths_give_the_same_gradients(self):
        torch.set_float32_matmul_precision("highest")
        h, W, b, dead, A, B = make(500, 48, 640, 20, 40, 0.15, hot=5, hot_dead=3)
        outs = []
        for ratio in (0, 10**9):
            old, se.DENSE_BACKWARD_RATIO = se.DENSE_BACKWARD_RATIO, ratio
            try:
                outs.append(run(se.topk_encode, h, W, b, dead, 20, 40, A, B, req_h=True))
            finally:
                se.DENSE_BACKWARD_RATIO = old
        for name in ("dW", "db", "dh"):
            err = rel(outs[0][name], outs[1][name])
            note(f"sparse vs dense path {name}", err)
            self.assertLess(err, 1e-5, name)


@unittest.skipUnless(CUDA, "needs CUDA and Triton")
class CudaPieces(unittest.TestCase):
    def test_select_kernel_matches_torch_topk_for_many_row_widths(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        for F in (3, 16, 17, 100, 512, 1000, 2048, 4096, 8192, 12000):
            for k in sorted({1, min(7, F), min(32, F), F}):
                mm = torch.randn(33, F, device="cuda", generator=g)
                b = torch.randn(F, device="cuda", generator=g)
                dead = torch.rand(F, device="cuda", generator=g) < 0.2
                vals, idx, av, ai, _ = se._select(mm, b, k, dead, 5, int(dead.sum()))
                r = torch.relu(mm + b)
                check_selection(self, vals, idx, r, k)
                check_selection(self, av, ai, r.masked_fill(~dead, 0), min(5, F))

    def test_rows_with_fewer_positives_than_k(self):
        mm = -torch.rand(40, 300, device="cuda")
        mm[:, :3] = 1.0 + torch.rand(40, 3, device="cuda")
        vals, idx, *_ = se._select(mm, torch.zeros(300, device="cuda"), 8, None, 0)
        r = torch.relu(mm)
        check_selection(self, vals, idx, r, 8)
        self.assertTrue(((vals > 0).sum(-1) == 3).all())

    def test_all_values_equal(self):
        mm = torch.full((5, 70), 2.0, device="cuda")
        vals, idx, *_ = se._select(mm, torch.zeros(70, device="cuda"), 9, None, 0)
        self.assertTrue((vals == 2.0).all())
        self.assertTrue((idx.sort(-1).values.diff(dim=-1) > 0).all())


if __name__ == "__main__":
    try:
        unittest.main(exit=False)
    finally:
        print("worst relative errors seen:")
        for name, value in sorted(ERRORS.items()):
            print(f"  {name:48s} {value:.2e}")
