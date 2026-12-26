"""Check public module contracts with synthetic CPU tensors."""
import unittest

import torch

from models.modules import DEC, OSP, RBR, margin_loss


class MissingChannels(unittest.TestCase):
    def test_pool_excludes_missing_tokens(self):
        x = torch.tensor([[[2.], [1000.], [6.]]], requires_grad=True)
        mask = torch.tensor([[True, False, True]])
        pooled = OSP(x, mask)
        torch.testing.assert_close(pooled, torch.tensor([[4.]]))
        pooled.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[0.5], [0.], [0.5]]]))

    def test_branch_fraction_per_sample(self):
        channel = torch.tensor([[2.], [2.]])
        temporal = torch.tensor([[8.], [8.]])
        mask = torch.tensor([[True, True], [False, True]])
        torch.testing.assert_close(RBR(channel, temporal, mask), torch.tensor([[10.], [6.]]))

    def test_dec_corrects_only_missing_channels(self):
        m = DEC(3, 2, limit=0.5)
        with torch.no_grad():
            m.output.bias.fill_(1.0)
        mask = torch.tensor([[True, False, True], [False, True, True]])
        scores = torch.zeros(2, 2)
        delta = m(torch.zeros(2, 8, 3), mask, scores, scores)
        self.assertEqual(delta.shape, (2, 8, 3))
        self.assertTrue((delta[mask[:, None, :].expand_as(delta)] == 0).all())
        self.assertTrue((delta[(~mask)[:, None, :].expand_as(delta)] > 0).all())
        self.assertTrue((delta.abs() <= 0.5).all())

    def test_margin_ignores_incorrect_teacher(self):
        full = torch.tensor([[2., 0.], [0., 2.]])
        repaired = torch.zeros_like(full)
        candidate = torch.zeros_like(full, requires_grad=True)
        loss, fraction = margin_loss(full, repaired, candidate, torch.tensor([0, 0]))
        self.assertEqual(fraction, 0.5)
        loss.backward()
        self.assertGreater(candidate.grad[0].abs().sum().item(), 0)
        self.assertEqual(candidate.grad[1].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
