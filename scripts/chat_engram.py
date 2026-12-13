"""Interactive English chat & evaluation runner for Yunagi SOTA v4 + Engram checkpoints (.bin TSKI v1).

Runs on CPU (zero GPU conflict with training) using exact bit-matched SOTA v4 + Layer-2 Engram math.
"""
import argparse
import math
import struct
import sys
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


# ============================================================================
# Exact Bit-Matched Engram Multi-Head Prime Multiplicative-XOR Hash (engram.rs)
# ============================================================================
MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def next_distinct_prime(n: int, used: set) -> int:
    if n < 101:
        n = 101
    if n % 2 == 0:
        n += 1
    while True:
        if is_prime(n) and n not in used:
            return n
        n += 2


def build_engram_heads(layer_idx: int, target_params: int, heads_per_order: int, d_head: int, seed: int):
    total_heads = 2 * heads_per_order
    target_rows = max(target_params // d_head, total_heads * 1024)
    bi_rows_each = max((target_rows * 2) // (5 * heads_per_order), 1024)
    tri_rows_each = max((target_rows * 3) // (5 * heads_per_order), 1024)
    used = set()
    heads = []
    row_offset = 0
    hseed = splitmix64(seed ^ (((layer_idx + 1) * 0x517CC1B727220A95) & MASK64))
    for order_idx in range(2):
        order = order_idx + 2
        want = bi_rows_each if order == 2 else tri_rows_each
        for _ in range(heads_per_order):
            p = next_distinct_prime(want, used)
            used.add(p)
            hseed = splitmix64(hseed)
            m0 = splitmix64(hseed) | 1
            m1 = splitmix64(m0) | 1
            m2 = splitmix64(m1) | 1
            xor_seed = splitmix64(m2)
            heads.append((order, p, row_offset, m0, m1, m2, xor_seed))
            row_offset += p
    return heads, row_offset


def hash_ids(ids: list[int], heads) -> np.ndarray:
    t = len(ids)
    h_tot = len(heads)
    out = np.empty((t, h_tot), dtype=np.int64)
    for i in range(t):
        x0 = (ids[i] + 1) & MASK64
        x1 = ((ids[i - 1] if i >= 1 else 0) + 1) & MASK64
        x2 = ((ids[i - 2] if i >= 2 else 0) + 1) & MASK64
        for hi, (order, prime, row_off, m0, m1, m2, xor_seed) in enumerate(heads):
            mix = ((x0 * m0) & MASK64) ^ ((x1 * m1) & MASK64) ^ xor_seed
            if order >= 3:
                mix ^= (x2 * m2) & MASK64
            mix ^= mix >> 33
            mix = (mix * 0xFF51AFD7ED558CCD) & MASK64
            mix ^= mix >> 33
            out[i, hi] = row_off + (mix % prime)
    return out


# ============================================================================
# TSKI v1 Checkpoint Loader (supports BF16 tensors + Engram table)
# ============================================================================
def load_tski(path: str) -> dict[str, torch.Tensor]:
    tensors = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"TSKI", f"Bad magic: {magic}"
        ver, n_tensors = struct.unpack("<II", f.read(8))
        assert ver == 1, f"Unsupported version: {ver}"
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode("utf-8")
            (nel,) = struct.unpack("<Q", f.read(8))
            raw = np.frombuffer(f.read(nel * 2), dtype=np.uint16).copy()
            # Keep giant Engram table in BF16 (~300 MB) and cast small weights to FP32 for fast CPU matmul
            t_bf16 = torch.from_numpy(raw).view(torch.bfloat16)
            tensors[name] = t_bf16 if name.endswith("eng_table") else t_bf16.float()
    return tensors


def rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class YunagiSotaEngram:
    def __init__(self, ckpt_path: str, d=768, l=12, h=12, hd=64, d_ff=3072, vocab=32768,
                 engram_layer=2, engram_params=150_000_000, engram_heads=4, engram_dhead=64, seed=12345):
        self.d, self.l, self.h, self.hd, self.d_ff, self.vocab = d, l, h, hd, d_ff, vocab
        self.engram_layer = engram_layer
        self.engram_dhead = engram_dhead
        self.w = load_tski(ckpt_path)

        # Reshape 2D weights
        self.embed = self.w["embed"].view(vocab, d)
        self.lm_head = self.w.get("lm_head", self.w["embed"]).view(vocab, d)
        self.smear_w = self.w["smear_w"]
        self.smear_lam = float(self.w["smear_lam"].item())
        self.backout_lam = float(self.w["backout_lam"].item())

        self.has_engram = f"l{engram_layer}.eng_table" in self.w
        if self.has_engram:
            self.eng_heads, total_rows = build_engram_heads(engram_layer, engram_params, engram_heads, engram_dhead, seed)
            d_mem = 2 * engram_heads * engram_dhead
            self.eng_table = self.w[f"l{engram_layer}.eng_table"].view(total_rows, engram_dhead)
            self.eng_wk = self.w[f"l{engram_layer}.eng_wk"].view(d, d_mem)
            self.eng_wv = self.w[f"l{engram_layer}.eng_wv"].view(d, d_mem)
            self.eng_wconv = self.w[f"l{engram_layer}.eng_wconv"].view(4, d)

        # Precompute RoPE (base=100000, interleaved pairs)
        inv_freq = 100000.0 ** (-torch.arange(0, hd, 2, dtype=torch.float32) / hd)
        pos = torch.arange(0, 1024, dtype=torch.float32)
        ang = torch.outer(pos, inv_freq)
        self.cos = torch.cos(ang)
        self.sin = torch.sin(ang)

    @torch.no_grad()
    def forward(self, ids: list[int]) -> torch.Tensor:
        t = len(ids)
        idx = torch.tensor(ids, dtype=torch.long)
        x = rmsnorm(self.embed[idx])  # [T, D]

        # Smear gate
        if t > 1:
            g = self.smear_lam * torch.sigmoid(x[1:, :24] @ self.smear_w)
            x0 = x.clone()
            x0[1:] = x[1:] + g.unsqueeze(-1) * x[:-1]
        else:
            x0 = x.clone()

        h = x0
        v0 = None
        x_in_hist = [None] * self.l
        x_bo = None
        n_unet = self.l // 2 - 1
        bo_layer = self.l // 2
        scale = 1.44 / math.sqrt(self.hd)
        causal_mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)

        for li in range(self.l):
            rl = max(float(self.w[f"l{li}.resid_lam"].item()), 0.1)
            xl = float(self.w[f"l{li}.x0_lam"].item())
            if n_unet > 0 and (self.l - 1 - n_unet) <= li <= (self.l - 2):
                src = self.l - 1 - li
                sl = float(self.w[f"l{li}.skip_lam"].item())
                h = rl * h + xl * x0 + sl * x_in_hist[src]
            else:
                h = rl * h + xl * x0

            # Layer-2 Qwen4/DeepSeek Engram
            if self.has_engram and li == self.engram_layer:
                rids = torch.from_numpy(hash_ids(ids, self.eng_heads))  # [T, H_tot]
                e_mem = self.eng_table[rids].float().view(t, -1)        # [T, d_mem]
                k_e = e_mem @ self.eng_wk.t()
                v_e = e_mem @ self.eng_wv.t()
                dot = (rmsnorm(h) * rmsnorm(k_e)).sum(dim=-1, keepdim=True)
                alpha = torch.sigmoid(dot / math.sqrt(self.d))
                v_tilde = alpha * v_e
                v_norm = rmsnorm(v_tilde)
                # Causal dilated depthwise conv1d (ksz=4, dil=3)
                c = torch.zeros_like(v_norm)
                for m in range(4):
                    off = m * 3
                    if off == 0:
                        c = c + v_norm * self.eng_wconv[0]
                    elif t > off:
                        c[off:] = c[off:] + v_norm[:-off] * self.eng_wconv[m]
                h = h + v_tilde + F.silu(c)

            x_in_hist[li] = h
            h_n1 = rmsnorm(h)
            wqkv = self.w[f"l{li}.wqkv"].view(3 * self.d, self.d)
            qkv = h_n1 @ wqkv.t()
            q, k, v = qkv.split(self.d, dim=-1)
            q = q.view(t, self.h, self.hd)
            k = k.view(t, self.h, self.hd)
            v = v.view(t, self.h, self.hd)

            # Interleaved RoPE
            cs = self.cos[:t].unsqueeze(1)  # [T, 1, hd/2]
            sn = self.sin[:t].unsqueeze(1)
            q0, q1 = q[..., 0::2], q[..., 1::2]
            k0, k1 = k[..., 0::2], k[..., 1::2]
            q = torch.stack([q0 * cs - q1 * sn, q0 * sn + q1 * cs], dim=-1).flatten(-2)
            k = torch.stack([k0 * cs - k1 * sn, k0 * sn + k1 * cs], dim=-1).flatten(-2)

            # QK-Norm
            q = rmsnorm(q)
            k = rmsnorm(k)

            # Per-head input-dependent Value Residual
            if li == 0:
                v0 = v
            else:
                vg = self.w[f"l{li}.v_gate"].view(self.h, 33)
                lam = torch.sigmoid(h_n1[:, :32] @ vg[:, :32].t() + vg[:, 32])  # [T, H]
                v = (1.0 - lam.unsqueeze(-1)) * v + lam.unsqueeze(-1) * v0

            # Causal Attention
            qh = q.transpose(0, 1)  # [H, T, HD]
            kh = k.transpose(0, 1)
            vh = v.transpose(0, 1)
            att = (qh @ kh.transpose(-2, -1)) * scale + causal_mask
            att = F.softmax(att, dim=-1)
            out = (att @ vh).transpose(0, 1)  # [T, H, HD]

            # Per-head Attention Output Gate
            og = self.w[f"l{li}.o_gate"].view(self.h, 33)
            g_o = 2.0 * torch.sigmoid(h_n1[:, :32] @ og[:, :32].t() + og[:, 32])
            out = (out * g_o.unsqueeze(-1)).reshape(t, self.d)

            wo = self.w[f"l{li}.wo"].view(self.d, self.d)
            x_mid = h + out @ wo.t()

            h_n2 = rmsnorm(x_mid)
            w13 = self.w[f"l{li}.w13"].view(self.d_ff, self.d)
            w2 = self.w[f"l{li}.w2"].view(self.d, self.d_ff)
            z = F.relu(h_n2 @ w13.t()).pow(2)
            h = x_mid + z @ w2.t()

            if li == bo_layer:
                x_bo = h

        h = h - self.backout_lam * x_bo
        hf = rmsnorm(h)
        raw = hf @ self.lm_head.t()
        return 15.0 * torch.tanh(raw / 15.0)

    @torch.no_grad()
    def forward_step(self, tok_id: int, state: dict) -> torch.Tensor:
        """Exact single-token KV-cached forward pass (bit-identical to full forward, ~50x faster!)."""
        pos = state["pos"]
        x = rmsnorm(self.embed[tok_id].unsqueeze(0))  # [1, D]
        if pos > 0:
            g = self.smear_lam * torch.sigmoid(x[:, :24] @ self.smear_w)
            x0 = x + g.unsqueeze(-1) * state["prev_x"]
        else:
            x0 = x.clone()
        state["prev_x"] = x

        # Update token history for exact Engram bigram/trigram hashing
        t1 = state["t1"]
        t2 = state["t2"]
        state["t2"] = t1
        state["t1"] = tok_id

        h = x0
        v0 = None
        x_in_hist = [None] * self.l
        x_bo = None
        n_unet = self.l // 2 - 1
        bo_layer = self.l // 2
        scale = 1.44 / math.sqrt(self.hd)

        for li in range(self.l):
            rl = max(float(self.w[f"l{li}.resid_lam"].item()), 0.1)
            xl = float(self.w[f"l{li}.x0_lam"].item())
            if n_unet > 0 and (self.l - 1 - n_unet) <= li <= (self.l - 2):
                src = self.l - 1 - li
                sl = float(self.w[f"l{li}.skip_lam"].item())
                h = rl * h + xl * x0 + sl * x_in_hist[src]
            else:
                h = rl * h + xl * x0

            if self.has_engram and li == self.engram_layer:
                x0_h = (tok_id + 1) & MASK64
                x1_h = ((t1 if pos >= 1 else 0) + 1) & MASK64
                x2_h = ((t2 if pos >= 2 else 0) + 1) & MASK64
                rids = []
                for order, prime, row_off, m0, m1, m2, xor_seed in self.eng_heads:
                    mix = ((x0_h * m0) & MASK64) ^ ((x1_h * m1) & MASK64) ^ xor_seed
                    if order >= 3:
                        mix ^= (x2_h * m2) & MASK64
                    mix ^= mix >> 33
                    mix = (mix * 0xFF51AFD7ED558CCD) & MASK64
                    mix ^= mix >> 33
                    rids.append(row_off + (mix % prime))
                e_mem = self.eng_table[torch.tensor(rids, dtype=torch.long)].float().view(1, -1)
                k_e = e_mem @ self.eng_wk.t()
                v_e = e_mem @ self.eng_wv.t()
                dot = (rmsnorm(h) * rmsnorm(k_e)).sum(dim=-1, keepdim=True)
                alpha = torch.sigmoid(dot / math.sqrt(self.d))
                v_tilde = alpha * v_e
                v_norm = rmsnorm(v_tilde)  # [1, D]
                vh = state["eng_vnorm"]
                vh.append(v_norm.squeeze(0))
                c = v_norm * self.eng_wconv[0]
                for m in range(1, 4):
                    if pos >= m * 3:
                        c = c + vh[pos - m * 3].unsqueeze(0) * self.eng_wconv[m]
                h = h + v_tilde + F.silu(c)

            x_in_hist[li] = h
            h_n1 = rmsnorm(h)
            wqkv = self.w[f"l{li}.wqkv"].view(3 * self.d, self.d)
            qkv = h_n1 @ wqkv.t()
            q, k, v = qkv.split(self.d, dim=-1)
            q = q.view(1, self.h, self.hd)
            k = k.view(1, self.h, self.hd)
            v = v.view(1, self.h, self.hd)

            cs = self.cos[pos : pos + 1].unsqueeze(1)
            sn = self.sin[pos : pos + 1].unsqueeze(1)
            q0, q1 = q[..., 0::2], q[..., 1::2]
            k0, k1 = k[..., 0::2], k[..., 1::2]
            q = torch.stack([q0 * cs - q1 * sn, q0 * sn + q1 * cs], dim=-1).flatten(-2)
            k = torch.stack([k0 * cs - k1 * sn, k0 * sn + k1 * cs], dim=-1).flatten(-2)

            q = rmsnorm(q)
            k = rmsnorm(k)

            if li == 0:
                v0 = v
            else:
                vg = self.w[f"l{li}.v_gate"].view(self.h, 33)
                lam = torch.sigmoid(h_n1[:, :32] @ vg[:, :32].t() + vg[:, 32])
                v = (1.0 - lam.unsqueeze(-1)) * v + lam.unsqueeze(-1) * v0

            # Append K, V to cache [H, T_cur, HD]
            k_cur = k.transpose(0, 1)  # [H, 1, HD]
            v_cur = v.transpose(0, 1)
            if state["kv_k"][li] is None:
                state["kv_k"][li] = k_cur
                state["kv_v"][li] = v_cur
            else:
                state["kv_k"][li] = torch.cat([state["kv_k"][li], k_cur], dim=1)
                state["kv_v"][li] = torch.cat([state["kv_v"][li], v_cur], dim=1)

            qh = q.transpose(0, 1)  # [H, 1, HD]
            att = F.softmax((qh @ state["kv_k"][li].transpose(-2, -1)) * scale, dim=-1)
            out = (att @ state["kv_v"][li]).transpose(0, 1)  # [1, H, HD]

            og = self.w[f"l{li}.o_gate"].view(self.h, 33)
            g_o = 2.0 * torch.sigmoid(h_n1[:, :32] @ og[:, :32].t() + og[:, 32])
            out = (out * g_o.unsqueeze(-1)).reshape(1, self.d)

            wo = self.w[f"l{li}.wo"].view(self.d, self.d)
            x_mid = h + out @ wo.t()
            h_n2 = rmsnorm(x_mid)
            w13 = self.w[f"l{li}.w13"].view(self.d_ff, self.d)
            w2 = self.w[f"l{li}.w2"].view(self.d, self.d_ff)
            h = x_mid + F.relu(h_n2 @ w13.t()).pow(2) @ w2.t()

            if li == bo_layer:
                x_bo = h

        state["pos"] = pos + 1
        h = h - self.backout_lam * x_bo
        hf = rmsnorm(h)
        raw = hf @ self.lm_head.t()
        return (15.0 * torch.tanh(raw / 15.0)).squeeze(0)

    def generate(self, tok: Tokenizer, prompt: str, max_new=160, temp=0.75, top_p=0.9, rep_pen=1.12, stop_on_user=True):
        eos_id = tok.token_to_id("<eos>")
        ids = tok.encode(prompt).ids[-512:]
        state = {"pos": 0, "prev_x": None, "t1": 0, "t2": 0, "eng_vnorm": [], "kv_k": [None] * self.l, "kv_v": [None] * self.l}
        logits = None
        for tid in ids:
            logits = self.forward_step(tid, state)
        gen_ids = []
        for _ in range(max_new):
            if rep_pen > 1.0:
                for prev in set(ids[-64:]):
                    logits[prev] = logits[prev] / rep_pen if logits[prev] > 0 else logits[prev] * rep_pen
            if temp <= 0.0:
                nxt = int(torch.argmax(logits).item())
            else:
                probs = F.softmax(logits / temp, dim=-1)
                s_probs, s_idx = torch.sort(probs, descending=True)
                cdf = torch.cumsum(s_probs, dim=-1)
                mask = cdf - s_probs > top_p
                s_probs[mask] = 0.0
                s_probs /= s_probs.sum()
                pick = torch.multinomial(s_probs, 1).item()
                nxt = int(s_idx[pick].item())
            if nxt == eos_id:
                break
            ids.append(nxt)
            gen_ids.append(nxt)
            if stop_on_user:
                txt = tok.decode(gen_ids)
                if "\nUser:" in txt or "\nAssistant:" in txt:
                    return txt.split("\nUser:")[0].split("\nAssistant:")[0].strip()
            if state["pos"] >= 1020:
                break
            logits = self.forward_step(nxt, state)
        return tok.decode(gen_ids).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", default="data/bpe_32k.json")
    ap.add_argument("--engram-params", type=int, default=150_000_000)
    ap.add_argument("--eval-val", default="", help="Optional val.bin path to verify exact PPL parity with CUDA")
    ap.add_argument("--prompt", default="", help="Single prompt completion or chat turn")
    ap.add_argument("--chat", action="store_true", help="Interactive multi-turn chat loop")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.75)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tok)
    print(f"Loading {args.ckpt} ...", flush=True)
    model = YunagiSotaEngram(args.ckpt, engram_params=args.engram_params)
    print(f"Loaded! has_engram={model.has_engram}", flush=True)

    if args.eval_val:
        arr = np.fromfile(args.eval_val, dtype=np.uint16)
        losses = []
        for s in range(0, min(len(arr) - 513, 512 * 16), 512):
            xs = arr[s : s + 512].tolist()
            ys = torch.tensor(arr[s + 1 : s + 513].astype(np.int64))
            logits = model.forward(xs)
            losses.append(F.cross_entropy(logits, ys).item())
        ppl = math.exp(sum(losses) / len(losses))
        print(f"Exact Python verify Val PPL (first {len(losses)} seqs): {ppl:.2f}")
        return

    if args.prompt:
        print(model.generate(tok, args.prompt, max_new=args.max_new, temp=args.temp, stop_on_user=args.prompt.endswith("Assistant:")))
        return

    if args.chat:
        history = []
        print("\n=== Yunagi 286M Engram Chat (type 'quit' or 'reset') ===")
        while True:
            try:
                user = input("\nYou: ").strip()
            except EOFError:
                break
            if not user or user.lower() == "quit":
                break
            if user.lower() == "reset":
                history.clear()
                print("(conversation cleared)")
                continue
            history.append(f"User: {user}")
            prompt = "\n".join(history[-6:]) + "\nAssistant:"
            reply = model.generate(tok, prompt, max_new=args.max_new, temp=args.temp, stop_on_user=True)
            print(f"Yunagi: {reply}")
            history.append(f"Assistant: {reply}")


if __name__ == "__main__":
    main()
