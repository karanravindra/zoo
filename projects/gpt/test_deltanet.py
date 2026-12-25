import copy
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from deltanet import GatedDeltaNet, param_count


def recurrent(model, x, reset, initial=None):
    b, t, _ = x.shape
    h, d = model.n_heads, model.head_dim
    q = F.normalize(model.q_proj(x).view(b, t, h, d).float(), dim=-1)
    k = F.normalize(model.k_proj(x).view(b, t, h, d).float(), dim=-1)
    v = model.v_proj(x).view(b, t, h, d).float()
    beta = model.beta_proj(x).float().sigmoid()
    decay = (-F.softplus(model.decay_proj(x).float())).exp()
    state = x.new_zeros(b, h, d, d, dtype=torch.float32) if initial is None else initial
    outputs = []
    for i in range(t):
        if reset is not None:
            state = state * (~reset[:, i])[:, None, None, None]
        state = state * decay[:, i, :, None, None]
        prediction = torch.einsum("bhd,bhdv->bhv", k[:, i], state)
        update = beta[:, i, :, None] * (v[:, i] - prediction)
        state = state + k[:, i, :, :, None] * update[:, :, None, :]
        outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, i], state))
    y = torch.stack(outputs, dim=1)
    y = model.out_norm(y.to(x.dtype)).reshape(b, t, h * d)
    return model.out_proj(y * F.silu(model.gate_proj(x))), state


class DeltaNetTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.cfg = SimpleNamespace(dim=12, n_heads=3, head_dim=4, norm_eps=1e-5)
        self.model = GatedDeltaNet(self.cfg)
        self.model.chunk_size = 4

    def test_count(self):
        self.assertEqual(param_count(self.cfg), sum(p.numel() for p in self.model.parameters()))

    def test_recurrence_and_gradients(self):
        for use_reset in (False, True):
            with self.subTest(use_reset=use_reset):
                model = copy.deepcopy(self.model)
                ref = copy.deepcopy(self.model)
                x = torch.randn(2, 11, 12, requires_grad=True)
                xr = x.detach().clone().requires_grad_()
                reset = torch.tensor([[0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0],
                                      [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1]], dtype=torch.bool) if use_reset else None
                initial = torch.randn(2, 3, 4, 4)
                cache = {"state": initial.clone()}
                y = model(x, reset, cache)
                yr, sr = recurrent(ref, xr, reset, initial)
                torch.testing.assert_close(y, yr, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(cache["state"], sr, atol=2e-6, rtol=2e-5)
                (y.square().sum() + cache["state"].square().sum()).backward()
                (yr.square().sum() + sr.square().sum()).backward()
                torch.testing.assert_close(x.grad, xr.grad, atol=3e-6, rtol=1e-4)
                for p, pr in zip(model.parameters(), ref.parameters()):
                    torch.testing.assert_close(p.grad, pr.grad, atol=5e-6, rtol=2e-4)

    def test_cached_parity(self):
        x = torch.randn(2, 13, 12)
        reset = torch.rand(2, 13) < 0.25
        whole = self.model(x, reset)
        cache = {}
        parts = [self.model(x[:, a:b], reset[:, a:b], cache) for a, b in [(0, 1), (1, 6), (6, 9), (9, 13)]]
        torch.testing.assert_close(torch.cat(parts, dim=1), whole, atol=2e-6, rtol=2e-5)
        self.assertEqual(cache["state"].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
