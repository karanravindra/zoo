"""`zoo.nn.image.pgn`: the injected gradient and the student's training signal. A fake LPIPS keeps the tests offline."""

import unittest

import torch
import torch.nn as nn

from zoo.nn.image import PGNLoss, PGNStudent


class FakeLPIPS(nn.Module):
    """A per-image distance from a frozen random conv net, shape (B, 1, 1, 1) like lpips.LPIPS."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.f = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Tanh(), nn.Conv2d(8, 8, 3, stride=2, padding=1)).requires_grad_(False)

    def forward(self, a, b):
        return (self.f(a) - self.f(b)).pow(2).mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1)


def pair(n=4, size=32):
    torch.manual_seed(0)
    x = torch.rand(n, 3, size, size) * 2 - 1
    return (x + 0.3 * torch.randn_like(x)).clamp(-1, 1), x


class StudentTests(unittest.TestCase):
    def test_shape_bound_and_zero_start(self):
        s = PGNStudent(width=8, bound=1.1)
        out = s(*pair(2, 48))
        self.assertEqual(out.shape, (2, 3, 48, 48))
        self.assertEqual(out.abs().max().item(), 0.0)  # starts with the proxy target P = 0
        nn.init.normal_(s.out.weight, std=5.0)
        self.assertLessEqual(s(*pair(2, 48)).abs().max().item(), 1.1 + 1e-5)
        with self.assertRaises(ValueError):
            s(torch.zeros(1, 3, 40, 40), torch.zeros(1, 3, 40, 40))


class TermTests(unittest.TestCase):
    def setUp(self):
        self.lp = FakeLPIPS()
        self.recon, self.x = pair()
        self.loss = PGNLoss(width=8)

    def test_refresh_step_is_exactly_the_true_lpips_loss(self):
        """Value and gradient with respect to the reconstruction equal those of `weight * lpips.mean()`."""
        a, b = self.recon.clone().requires_grad_(True), self.recon.clone().requires_grad_(True)
        term, student_loss, _ = self.loss.term(self.lp, a, self.x, 0.7, refresh=True)
        term.backward()
        ref = 0.7 * self.lp(b, self.x).mean()
        ref.backward()
        torch.testing.assert_close(term.detach(), ref.detach())
        torch.testing.assert_close(a.grad, b.grad)
        self.assertGreater(student_loss.item(), 0)

    def test_chunked_true_gradient_is_the_same(self):
        outs = []
        for chunk in (0, 1, 3):
            a = self.recon.clone().requires_grad_(True)
            loss = PGNLoss(width=8)
            term, student_loss, logs = loss.term(self.lp, a, self.x, 0.7, refresh=True, chunk=chunk)
            term.backward()
            outs.append((a.grad, term.detach(), logs["train/lpips"], loss.scale.clone()))
        for o in outs[1:]:
            for u, v in zip(outs[0], o):
                torch.testing.assert_close(u, v)

    def test_other_steps_inject_the_students_gradient_and_train_nothing(self):
        torch.manual_seed(0)
        self.loss.scale.fill_(2.0)
        for p in self.loss.student.parameters():
            p.data.normal_(std=0.05)
        a = self.recon.clone().requires_grad_(True)
        term, student_loss, _ = self.loss.term(self.lp, a, self.x, 0.7, refresh=False)
        term.backward()
        self.assertEqual(term.item(), 0.0)
        self.assertEqual(student_loss.item(), 0.0)
        with torch.no_grad():
            expected = 0.7 / len(self.x) * 2.0 * self.loss.kappa * (self.recon - self.loss.student(self.recon, self.x))
        torch.testing.assert_close(a.grad, expected)
        self.assertTrue(all(p.grad is None for p in self.loss.student.parameters()))

    def test_a_reconstruction_outside_the_pixel_range_is_pulled_back(self):
        """The failure of the first version (a bounded push: L1 in the millions): the injected gradient is that of an MSE to a target within the pixel range, so far from it the descent direction points back."""
        self.loss.scale.fill_(1.0)
        for p in self.loss.student.parameters():
            p.data.normal_(std=0.2)
        for far in (50.0, -50.0):
            a = torch.full_like(self.recon, far).requires_grad_(True)
            term, _, _ = self.loss.term(self.lp, a, self.x, 1.0, refresh=False)
            term.backward()
            self.assertTrue(((a.grad > 0) if far > 0 else (a.grad < 0)).all())  # gradient descent lowers a positive value and raises a negative one
            self.assertGreater(a.grad.abs().min().item(), 0.5 * 2.0 * (abs(far) - 1.1) / len(self.x))

    def test_the_student_loss_reaches_only_the_student(self):
        a = self.recon.clone().requires_grad_(True)
        _, student_loss, _ = self.loss.term(self.lp, a, self.x, 1.0, refresh=True)
        student_loss.backward()
        self.assertIsNone(a.grad)

    def test_running_scale_starts_at_the_first_rms_then_averages(self):
        self.loss.term(self.lp, self.recon.clone().requires_grad_(True), self.x, 1.0, refresh=True)
        first = self.loss.scale.item()
        d = self.recon.clone().requires_grad_(True)
        g = torch.autograd.grad(self.lp(d, self.x).sum(), d)[0]
        self.assertAlmostEqual(first, g.pow(2).mean().sqrt().item(), places=6)
        self.loss.term(self.lp, (self.recon * 0.5).requires_grad_(True), self.x, 1.0, refresh=True)
        self.assertNotAlmostEqual(self.loss.scale.item(), first, places=9)

    def test_the_student_learns_the_gradient(self):
        """Fit on a fixed pair for a few hundred steps: the cosine to the true gradient rises from its starting value (P = 0 already gives a small positive one) to above 0.5."""
        loss = PGNLoss(width=8)
        opt = torch.optim.AdamW(loss.parameters(), lr=3e-3)
        cos = []
        for _ in range(250):
            _, student_loss, logs = loss.term(self.lp, self.recon.clone().requires_grad_(True), self.x, 1.0, refresh=True)
            opt.zero_grad()
            student_loss.backward()
            opt.step()
            cos.append(logs["pgn/cos"].item())
        self.assertGreater(cos[-1], cos[0] + 0.3, (cos[0], cos[-10:]))
        self.assertGreater(cos[-1], 0.5, cos[-10:])
        self.assertGreater(loss.cos_ema, 0.3)


if __name__ == "__main__":
    unittest.main()
