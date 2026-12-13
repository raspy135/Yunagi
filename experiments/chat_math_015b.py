#!/usr/bin/env python3
"""Interactive <think> English Math Chat + Official Held-Out GSM8K Evaluator for Tsuki-Math-0.15B."""
import argparse, re, time
from pathlib import Path
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from train_math_015b import TsukiMath015B


def normalize_num(s: str):
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s.lower()


def extract_pred_answer(text: str):
    m = re.search(r"####\s*([^\n<]+)", text)
    if m:
        return normalize_num(m.group(1))
    after = text.split("</think>")[-1] if "</think>" in text else text
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", after)
    return normalize_num(nums[-1]) if nums else None


def extract_gold_answer(ans_text: str):
    m = re.search(r"####\s*([^\n]+)", ans_text)
    return normalize_num(m.group(1)) if m else None


@torch.no_grad()
def solve_question(model, tok, device, question: str, max_tokens: int = 384, temperature: float = 0.0):
    prompt = f"<|user|>{question.strip()}<|end|><|assistant|><think>\n"
    ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=max_tokens, temperature=temperature, stop_ids=(0, 6))
    gen = tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=False)
    gen = gen.replace("<|end|>", "").replace("<eos>", "").strip()
    return gen


def run_gsm8k(model, tok, device, parquet_path: str, limit: int = 200, max_tokens: int = 384):
    tbl = pq.read_table(parquet_path)
    qs = tbl["question"].to_pylist()
    ans = tbl["answer"].to_pylist()
    n = min(limit, len(qs)) if limit > 0 else len(qs)
    correct = 0
    t0 = time.time()
    for i in range(n):
        gold = extract_gold_answer(ans[i])
        gen = solve_question(model, tok, device, qs[i], max_tokens=max_tokens, temperature=0.0)
        pred = extract_pred_answer(gen)
        ok = (pred is not None and gold is not None and pred == gold)
        correct += int(ok)
        if i < 5 or (i + 1) % 25 == 0 or i + 1 == n:
            print(f"[{i+1:4d}/{n}] acc={100*correct/(i+1):5.1f}% ({correct}/{i+1}) | gold={gold} pred={pred} {'OK' if ok else 'X'} | {time.time()-t0:.1f}s")
            if i < 3:
                print(f"  Q: {qs[i][:120]}")
                print(f"  Model: <think> {gen[:240].replace(chr(10), ' | ')}")
    print(f"\nGSM8K Held-Out Exact-Match Accuracy ({n} problems): {correct}/{n} = {100*correct/n:.2f}%")


def run_chat(model, tok, device, max_tokens: int = 384, temperature: float = 0.0):
    print("Tsuki-Math-0.15B Interactive Chat (type 'quit' to exit)")
    print("-" * 60)
    while True:
        try:
            q = input("\nYou> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("quit", "exit"):
            break
        t0 = time.time()
        gen = solve_question(model, tok, device, q, max_tokens=max_tokens, temperature=temperature)
        dt = time.time() - t0
        if "</think>" in gen:
            think, final = gen.split("</think>", 1)
            print(f"\n[think]\n{think.strip()}\n[/think]")
            print(f"\nAnswer> {final.strip()}  ({dt:.2f}s)")
        else:
            print(f"\nModel> {gen}  ({dt:.2f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/tsuki_math_015b/final_weights.pt")
    ap.add_argument("--tokenizer", default="data/math_015b/math_bpe_32k.json")
    ap.add_argument("--eval-gsm8k", action="store_true")
    ap.add_argument("--gsm8k-path", default="data/math_015b/gsm8k_test.parquet")
    ap.add_argument("--n", type=int, default=200, help="Number of GSM8K test problems (0 = all 1319)")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--ask", default="", help="Ask a single question non-interactively")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = TsukiMath015B(**ckpt["cfg"]).to(device).bfloat16()
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = Tokenizer.from_file(args.tokenizer)
    print(f"Loaded {args.ckpt} (step={ckpt.get('step')}, params={sum(p.numel() for p in model.parameters())/1e6:.2f}M)")

    if args.ask:
        gen = solve_question(model, tok, device, args.ask, max_tokens=args.max_tokens, temperature=args.temp)
        print(f"<think>\n{gen}")
    elif args.eval_gsm8k:
        run_gsm8k(model, tok, device, args.gsm8k_path, limit=args.n, max_tokens=args.max_tokens)
    else:
        run_chat(model, tok, device, max_tokens=args.max_tokens, temperature=args.temp)


if __name__ == "__main__":
    main()
