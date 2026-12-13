"""Run with python experiments/test_compact_adam.py on a CUDA machine."""
import unittest

import torch
from compact_adam import CompactAdam


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CompactTest(unittest.TestCase):
    def test_packed_qkv(self):
        # Neither boundary is aligned to the kernel tile.
        p = torch.nn.Parameter(torch.zeros(3, 777, device="cuda", dtype=torch.bfloat16))
        opt = CompactAdam([dict(params=[p], split_qkv=True)], .001)
        p.grad = torch.ones_like(p)
        opt.step()
        expected = torch.tensor([-.000625, -.000625, -.0015], device="cuda")
        torch.testing.assert_close(p.float() + opt.state[p]["error"],
                                   expected[:, None].expand_as(p), rtol=0., atol=1e-7)

    def test_reference(self):
        torch.manual_seed(11)
        for ahead in (False, True):
            p = torch.nn.Parameter(torch.randn(1031, device="cuda", dtype=torch.bfloat16))
            opt = CompactAdam([dict(params=[p], weight_decay=.1)], .0006, ahead)
            w = p.detach().float()
            m, v, e = (torch.zeros_like(w) for _ in range(3))
            for t in range(1, 12):
                p.grad = torch.randn_like(p)
                g = p.grad.float()
                m = .9 * m + .1 * g
                v = .95 * v + .05 * g.square()
                num = (.9 * m + .1 * g if ahead else m) / (1 - .9 ** (t + ahead))
                update = num / ((v / (1 - .95 ** t)).sqrt() + 1e-8)
                delta = e - .0006 * (update + .1 * (w + e))
                new = (w + delta).bfloat16().float()
                e = (delta - (new - w)).bfloat16().float()
                w = new
                m, v = m.bfloat16().float(), v.bfloat16().float()
                opt.step()
                state = opt.state[p]
                self.assertEqual(state["step"], t)
                torch.testing.assert_close(p.float() + state["error"].float(), w + e,
                                           atol=3e-5, rtol=3e-5)

    def test_sub_ulp_updates(self):
        p = torch.nn.Parameter(torch.ones(1, device="cuda", dtype=torch.bfloat16))
        opt = CompactAdam([p], .0001)
        opt.step()
        self.assertFalse(opt.state)
        p.grad = torch.ones_like(p)
        for _ in range(40):
            opt.step()
        self.assertLess(p.item(), 1.)
        self.assertAlmostEqual((p.float() + opt.state[p]["error"]).item(), .996, places=4)


if __name__ == "__main__":
    unittest.main()
