import unittest
import torch
import torch.nn.functional as F

from zoo.nn.masks import build_masks, causal_mask


def reference(idx, eot, window):
    doc = (idx == eot).cumsum(1)
    pos = torch.arange(idx.shape[1], device=idx.device)
    delta = pos[:, None] - pos[None, :]
    mask = (delta >= 0) & (doc[:, :, None] == doc[:, None, :])
    if window is not None:
        mask &= delta < window
    return mask[:, None]


class AttentionMaskTests(unittest.TestCase):
    def test_cpu_reference(self):
        for length in (1, 127, 128, 129, 259):
            for window in (None, 1, 17, 128, 300):
                with self.subTest(length=length, window=window):
                    idx = torch.ones(3, length, dtype=torch.long)
                    idx[0, ::11] = 0
                    idx[1, max(0, length // 2 - 1):length // 2 + 1] = 0
                    global_mask, local_mask = build_masks(idx, 0, window)
                    torch.testing.assert_close(global_mask, reference(idx, 0, None))
                    if window is None:
                        self.assertIsNone(local_mask)
                    else:
                        torch.testing.assert_close(local_mask, reference(idx, 0, window))

    def test_cpu_causal_mask_matches_reference(self):
        idx = torch.ones(2, 40, dtype=torch.long)
        idx[0, ::7] = 0
        for window in (0, 5):
            with self.subTest(window=window):
                torch.testing.assert_close(causal_mask(idx, 0, window, docs=True), reference(idx, 0, window or None))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_flex_output_and_gradient(self):
        from torch.nn.attention.flex_attention import flex_attention

        torch.manual_seed(42)
        flex = torch.compile(flex_attention)
        for length, window in ((127, None), (128, 1), (129, 17), (259, 128), (260, 400)):
            with self.subTest(length=length, window=window):
                idx = torch.ones(2, length, dtype=torch.long, device="cuda")
                idx[0, ::43] = 0
                idx[1, 127:130] = 0
                masks = build_masks(idx, 0, window)
                for mask, width in zip(masks, (None, window)):
                    if mask is None:
                        continue
                    inputs = [torch.randn(2, 2, length, 32, device="cuda", requires_grad=True) for _ in range(3)]
                    copied = [x.detach().clone().requires_grad_() for x in inputs]
                    actual = flex(*inputs, block_mask=mask)
                    expected = F.scaled_dot_product_attention(*copied, attn_mask=reference(idx, 0, width))
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    expected.backward(grad)
                    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)
                    for x, y in zip(inputs, copied):
                        torch.testing.assert_close(x.grad, y.grad, atol=5e-4, rtol=5e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_compiled_mask_construction(self):
        from torch.nn.attention.flex_attention import flex_attention

        def run(idx, q, k, v):
            global_mask, local_mask = build_masks(idx, 0, 33)
            return flex_attention(q, k, v, block_mask=global_mask), flex_attention(q, k, v, block_mask=local_mask)

        compiled = torch.compile(run, fullgraph=True)
        idx = torch.randint(0, 8, (2, 129), device="cuda")
        q, k, v = (torch.randn(2, 1, 129, 32, device="cuda", requires_grad=True) for _ in range(3))
        outputs = compiled(idx, q, k, v)
        for output, window in zip(outputs, (None, 33)):
            expected = F.scaled_dot_product_attention(q, k, v, attn_mask=reference(idx, 0, window))
            torch.testing.assert_close(output, expected, atol=3e-4, rtol=3e-4)
        sum(x.sum() for x in outputs).backward()
        self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v)))


if __name__ == "__main__":
    unittest.main()
