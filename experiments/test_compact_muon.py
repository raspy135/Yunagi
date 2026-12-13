"""Unit tests for 8-bit CompactMuon and exact Chunked Linear-CE."""
import math
import unittest

import torch
import torch.nn.functional as F

from compact_muon import CompactMuon, chunked_linear_ce, newton_schulz5


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CompactMuonTest(unittest.TestCase):
    def test_newton_schulz_orthogonality(self):
        torch.manual_seed(0)
        g = torch.randn(3, 128, 64, device="cuda", dtype=torch.bfloat16)
        o = newton_schulz5(g, steps=5).float()
        # Columns should be approximately orthonormal: O^T O ≈ I (within NS5 tolerance)
        gram = o.mT @ o
        eye = torch.eye(64, device="cuda").expand_as(gram)
        # Quintic NS5 pushes singular values into [0.7, 1.2], check well-conditioned
        s = torch.linalg.svdvals(o)
        self.assertGreater(s.min().item(), 0.65)
        self.assertLess(s.max().item(), 1.25)
        self.assertLess((gram - eye).abs().mean().item(), 0.15)

    def test_muon_q8_matches_fp32_direction(self):
        torch.manual_seed(7)
        p_q8 = torch.nn.Parameter(torch.randn(192, 64, device="cuda", dtype=torch.bfloat16))
        p_ref = p_q8.detach().clone().float()
        opt = CompactMuon(
            [dict(params=[p_q8], kind="muon", chunks=3, weight_decay=0.1)],
            lr=6e-4, muon_lr=3e-3, momentum=0.95,
        )
        m_ref = torch.zeros_like(p_ref)
        for _ in range(8):
            g = torch.randn_like(p_q8)
            p_q8.grad = g
            opt.step()

            m_ref = 0.95 * m_ref + 0.05 * g.float()
            u_ref = (0.95 * m_ref + 0.05 * g.float()).bfloat16()
            o_ref = newton_schulz5(u_ref.view(3, 64, 64), steps=5).reshape_as(p_ref).float()
            scale = 0.2 * math.sqrt(64)
            p_ref = p_ref - 3e-3 * (scale * o_ref + 0.1 * p_ref)

        p_eff = p_q8.float() + opt.state[p_q8]["error"].float()
        rel_err = (p_eff - p_ref).norm() / p_ref.norm()
        self.assertLess(rel_err.item(), 2e-3)
        # Verify int8 momentum state really is 1 byte/param
        self.assertEqual(opt.state[p_q8]["m_q"].dtype, torch.int8)
        self.assertEqual(opt.state[p_q8]["m_q"].numel(), p_q8.numel())

    def test_chunked_linear_ce_exact_gradients(self):
        torch.manual_seed(42)
        n, d, v = 2500, 128, 1024
        x1 = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.randn(v, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b1 = torch.randn(v, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = torch.randint(0, v, (n,), device="cuda", dtype=torch.long)

        x2 = x1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        b2 = b1.detach().clone().requires_grad_(True)

        logits = F.linear(x1, w1, b1)
        loss_ref = F.cross_entropy(logits.float(), y)
        loss_ref.backward()

        loss_chunk = chunked_linear_ce(x2, w2, b2, y, chunk_size=512)
        loss_chunk.backward()

        torch.testing.assert_close(loss_chunk, loss_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(x2.grad, x1.grad, rtol=2e-2, atol=2e-3)
        torch.testing.assert_close(w2.grad, w1.grad, rtol=2e-2, atol=2e-3)
        torch.testing.assert_close(b2.grad, b1.grad, rtol=2e-2, atol=2e-3)

    def test_stochastic_rounding_unbiased_sub_ulp(self):
        # Verify both positive and negative sub-ULP updates (1e-4 << BF16 ULP 0.0078125 at 1.0)
        for init_val, grad_sign, expected in [(1.0, 1.0, 0.996), (-1.0, -1.0, -0.996)]:
            p = torch.nn.Parameter(torch.full((65536,), init_val, device="cuda", dtype=torch.bfloat16))
            opt = CompactMuon(
                [dict(params=[p], kind="adam", weight_decay=0.0)],
                lr=1e-4, muon_lr=1e-4, stochastic_rounding=True, sr_seed=123,
            )
            p.grad = torch.full_like(p, grad_sign)
            for _ in range(40):
                opt.step()
            self.assertNotIn("error", opt.state[p])
            mean_val = p.float().mean().item()
            self.assertAlmostEqual(mean_val, expected, delta=4e-4)

        # Verify 2D Muon SR allocates no 'error' buffer and updates cleanly
        w = torch.nn.Parameter(torch.randn(128, 64, device="cuda", dtype=torch.bfloat16))
        opt2 = CompactMuon(
            [dict(params=[w], kind="muon", chunks=2, weight_decay=0.1)],
            lr=6e-4, muon_lr=4.8e-3, stochastic_rounding=True, sr_seed=7,
        )
        w0 = w.detach().clone()
        w.grad = torch.randn_like(w)
        opt2.step()
        self.assertNotIn("error", opt2.state[w])
        self.assertEqual(opt2.state[w]["m_q"].dtype, torch.int8)
        self.assertGreater((w.float() - w0.float()).norm().item(), 0.0)

    def test_zero_g_q8_multi_microbatch_equivalence(self):
        """Verify 3.02 B/p zero-G q8 fused backward hooks match FP32 momentum & free p.grad."""
        torch.manual_seed(99)
        lin = torch.nn.Linear(64, 128, bias=False, device="cuda", dtype=torch.bfloat16)
        w_ref = lin.weight.detach().clone().float()
        opt = CompactMuon(
            [dict(params=[lin.weight], kind="muon", chunks=2, weight_decay=0.1)],
            lr=6e-4, muon_lr=3e-3, momentum=0.95,
            stochastic_rounding=True, momentum_bits=8, zero_grad_accum=True, momentum_sr=False,
        )
        m_ref = torch.zeros_like(w_ref)
        K = 4
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            g_sum = torch.zeros_like(w_ref)
            for _bi in range(K):
                x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
                t = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
                y = lin(x)
                loss = F.mse_loss(y, t) / K
                # Capture exact ref grad before hook frees it
                g_exact = torch.autograd.grad(loss, lin.weight, retain_graph=True)[0].float()
                g_sum += g_exact
                loss.backward()
                self.assertIsNone(lin.weight.grad, "zero_grad_accum hook must free p.grad immediately!")
            opt.step()
            m_ref = 0.95 * m_ref + 0.05 * g_sum
            o_ref = newton_schulz5(m_ref.bfloat16().view(2, 64, 64), steps=5).reshape_as(w_ref).float()
            w_ref = w_ref - 3e-3 * (0.2 * math.sqrt(64) * o_ref + 0.1 * w_ref)

        # Check dequantized momentum directly (cos_sim > 0.999, rel_err < 0.025 over 20 int8 quant steps)
        st = opt.state[lin.weight]
        m_deq = (st["m_q"].float().view(-1, 128) * st["m_s"].float().unsqueeze(-1)).reshape_as(m_ref)
        m_cos = F.cosine_similarity(m_deq.flatten(), m_ref.flatten(), dim=0).item()
        m_rel_err = (m_deq - m_ref).norm() / m_ref.norm()
        self.assertGreater(m_cos, 0.999)
        self.assertLess(m_rel_err.item(), 0.025)
        rel_err = (lin.weight.float() - w_ref).norm() / w_ref.norm()
        self.assertLess(rel_err.item(), 1e-2)
        bd = opt.state_bytes_breakdown()
        self.assertEqual(bd["grad_bytes"], 0)
        self.assertAlmostEqual(bd["muon_bytes_per_param"], 3.015625, delta=1e-3)

    def test_q4_pack_unpack_unbiased_and_2p53_bytes(self):
        """Verify 2.53 B/p packed 4-bit momentum is unbiased under SR and uses 0.531 B/p state."""
        from compact_muon import _muon_accum_q4, _muon_dequant_q4
        import triton
        torch.manual_seed(11)
        n = 65536
        bs = 64
        n_blocks = triton.cdiv(n, bs)
        # Constant target tensor x; average many SR quant-dequant draws to check unbiasedness
        g = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.5
        acc = torch.zeros(n, device="cuda", dtype=torch.float32)
        trials = 128
        for t in range(trials):
            m_q = torch.zeros(n // 2, device="cuda", dtype=torch.uint8)
            m_s = torch.zeros(n_blocks, device="cuda", dtype=torch.bfloat16)
            out = torch.empty(n, device="cuda", dtype=torch.bfloat16)
            _muon_accum_q4[(n_blocks,)](g, m_q, m_s, n, 0.0, 1000 + t * 17, True, True, bs // 2)
            _muon_dequant_q4[(n_blocks,)](m_q, m_s, out, n, bs // 2)
            acc += out.float()
        mean_err = (acc / trials - g.float()).abs().mean().item()
        self.assertLess(mean_err, 0.025)

        # End-to-end 4-bit zero-G optimizer check + exact bytes/param
        lin = torch.nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.bfloat16)
        opt = CompactMuon(
            [dict(params=[lin.weight], kind="muon", chunks=2, weight_decay=0.1)],
            lr=6e-4, muon_lr=3e-3, stochastic_rounding=True,
            momentum_bits=4, zero_grad_accum=True, momentum_sr=True,
        )
        w0 = lin.weight.detach().clone()
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            (lin(torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)).pow(2).mean() / 2).backward()
            self.assertIsNone(lin.weight.grad)
        opt.step()
        self.assertGreater((lin.weight.float() - w0.float()).norm().item(), 0.0)
        bd = opt.state_bytes_breakdown()
        self.assertEqual(bd["grad_bytes"], 0)
        self.assertAlmostEqual(bd["muon_bytes_per_param"], 2.53125, delta=1e-3)

    def test_zero_g_with_torch_compile_and_subchunk_3d_moe(self):
        """Verify zero-G hooks work under torch.compile and sub-chunked 3D MoE NS5."""
        torch.manual_seed(5)
        mod = torch.nn.Sequential(
            torch.nn.Linear(64, 128, bias=False),
            torch.nn.SiLU(),
            torch.nn.Linear(128, 64, bias=False),
        ).cuda().bfloat16()
        opt = CompactMuon(
            [dict(params=list(mod.parameters()), kind="muon", chunks=1, weight_decay=0.1)],
            lr=6e-4, muon_lr=3e-3, stochastic_rounding=True,
            momentum_bits=8, zero_grad_accum=True,
        )
        compiled_mod = torch.compile(mod)
        opt.zero_grad(set_to_none=True)
        for _ in range(3):
            x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
            (compiled_mod(x).pow(2).mean() / 3).backward()
            for p in mod.parameters():
                self.assertIsNone(p.grad)
        opt.step()

        # Sub-chunked 3D MoE tensor (max_batch_elems smaller than single 3D param)
        exp_w = torch.nn.Parameter(torch.randn(16, 128, 64, device="cuda", dtype=torch.bfloat16))
        opt_moe = CompactMuon(
            [dict(params=[exp_w], kind="muon", chunks=16, weight_decay=0.1)],
            lr=6e-4, muon_lr=3e-3, stochastic_rounding=True,
            momentum_bits=4, zero_grad_accum=True, max_batch_elems=32768,
        )
        w0 = exp_w.detach().clone()
        opt_moe.zero_grad(set_to_none=True)
        (exp_w.pow(2).mean()).backward()
        self.assertIsNone(exp_w.grad)
        opt_moe.step()
        self.assertGreater((exp_w.float() - w0.float()).norm().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
