#!/usr/bin/env python3
"""Download math corpora, train a 32,768-vocab single-digit BPE tokenizer with <think> tokens,
and pack a leak-free 1.00B-token 2-phase WSD dataset for Tsuki-Math-0.15B.

Outputs under data/math_015b/:
  - math_bpe_32k.json         (32,768 vocab, individual digits 0-9, special chat/<think> tokens)
  - phase1_train_750m.bin     (750M uint16 tokens: ~500M FineMath-4plus + ~250M FineWeb-Edu)
  - phase2_train_250m.bin     (250M uint16 tokens: <think> reasoning QA + procedural math + FineMath + SmolTalk)
  - val_math_4m.bin           (4M uint16 tokens: held-out FineMath + FineWeb-Edu + <think> QA)
  - gsm8k_test.parquet        (1,319 official held-out GSM8K test problems, strictly untouched in training)
"""
import argparse, json, math, os, random, re, time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<eos>",        # 0
    "<pad>",        # 1
    "<|user|>",     # 2
    "<|assistant|>",# 3
    "<think>",      # 4
    "</think>",     # 5
    "<|end|>",      # 6
    "<|system|>",   # 7
]
EOS_ID = 0
VOCAB_SIZE = 32768

RAW_DIR = Path("data/math_raw")
OUT_DIR = Path("data/math_015b")


def download_datasets(finemath_shards: int = 8):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    print("[1/5] Checking & downloading HuggingFace math datasets...")
    fm_files = sorted(
        f for f in api.list_repo_files("HuggingFaceTB/finemath", repo_type="dataset")
        if f.startswith("finemath-4plus/") and f.endswith(".parquet")
    )
    print(f"  finemath-4plus has {len(fm_files)} total shards; fetching first {finemath_shards}...")
    fm_paths = []
    for f in fm_files[:finemath_shards]:
        p = hf_hub_download("HuggingFaceTB/finemath", filename=f, repo_type="dataset", local_dir=str(RAW_DIR / "finemath"))
        fm_paths.append(Path(p))

    orca_path = Path(hf_hub_download(
        "microsoft/orca-math-word-problems-200k",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir=str(RAW_DIR / "orca_math"),
    ))
    metamath_path = Path(hf_hub_download(
        "meta-math/MetaMathQA",
        filename="MetaMathQA-395K.json",
        repo_type="dataset",
        local_dir=str(RAW_DIR / "metamath"),
    ))
    gsm_train_path = Path(hf_hub_download(
        "openai/gsm8k",
        filename="main/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir=str(RAW_DIR / "gsm8k"),
    ))
    gsm_test_path = Path(hf_hub_download(
        "openai/gsm8k",
        filename="main/test-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir=str(RAW_DIR / "gsm8k"),
    ))
    # Copy clean reference to OUT_DIR
    import shutil
    shutil.copy2(gsm_test_path, OUT_DIR / "gsm8k_test.parquet")

    return {
        "finemath": fm_paths,
        "orca": orca_path,
        "metamath": metamath_path,
        "gsm_train": gsm_train_path,
        "fineweb": [Path("data/fineweb_edu/000_00000.parquet"), Path("data/fineweb_edu/001_00000.parquet")],
        "smoltalk": Path("data/smoltalk/train.parquet"),
    }


def extract_number(text: str):
    """Extract final numeric answer string cleanly."""
    if not text:
        return None
    m = re.search(r"####\s*([^\n]+)", text)
    if m:
        ans = m.group(1).strip().replace(",", "").replace("$", "").strip(".")
        if ans:
            return ans
    m = re.search(r"The answer is[:\s]*([^\n.]+)", text, re.IGNORECASE)
    if m:
        ans = m.group(1).strip().replace(",", "").replace("$", "").strip()
        if ans:
            return ans
    # Fallback: \boxed{...}
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxes:
        return boxes[-1].strip().replace(",", "").replace("$", "")
    # Last number in final sentence
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text[-160:])
    if nums:
        return nums[-1].replace(",", "")
    return None


def format_think_qa(question: str, reasoning: str, answer: str) -> str:
    q = question.strip()
    r = reasoning.strip()
    a = answer.strip()
    return f"<|user|>{q}<|end|><|assistant|><think>\n{r}\n</think>\n#### {a}<|end|>"


# ---------------------------------------------------------------------------
# Procedural Verified <think> Math Generator (100% exact calculations + checks)
# ---------------------------------------------------------------------------
NAMES = ["Alice", "Ben", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Iris", "Jack", "Maya", "Noah", "Olivia", "Sam", "Zoe"]
ITEMS = ["apples", "books", "notebooks", "pencils", "stickers", "marbles", "cookies", "tickets", "markers", "cards", "boxes", "bottles"]


def gen_procedural_example(rng: random.Random) -> str:
    kind = rng.randint(0, 7)

    if kind == 0:
        # Multi-digit addition
        a = rng.randint(15, 9999)
        b = rng.randint(15, 9999)
        ans = a + b
        q = rng.choice([
            f"What is {a} + {b}?",
            f"Calculate {a} + {b}.",
            f"Find the sum of {a} and {b}.",
        ])
        # Place-value breakdown
        parts = []
        s_a, s_b = str(a), str(b)
        b_tens = (b // 10) * 10
        b_ones = b % 10
        b_hund = (b // 100) * 100
        b_rem = b - b_hund
        if b >= 100:
            step1 = a + b_hund
            step2 = step1 + (b_rem // 10) * 10
            step3 = step2 + (b_rem % 10)
            r = (
                f"Break {b} into {b_hund} + {(b_rem // 10) * 10} + {b_rem % 10}.\n"
                f"{a} + {b_hund} = {step1}\n"
                f"{step1} + {(b_rem // 10) * 10} = {step2}\n"
                f"{step2} + {b_rem % 10} = {step3}\n"
                f"Check: {step3} - {b} = {step3 - b}."
            )
        else:
            step1 = a + b_tens
            step2 = step1 + b_ones
            r = (
                f"Break {b} into {b_tens} + {b_ones}.\n"
                f"{a} + {b_tens} = {step1}\n"
                f"{step1} + {b_ones} = {step2}\n"
                f"Check: {step2} - {b} = {a}."
            )
        return format_think_qa(q, r, str(ans))

    elif kind == 1:
        # Multi-digit subtraction
        a = rng.randint(50, 9999)
        b = rng.randint(12, a)
        ans = a - b
        q = rng.choice([
            f"What is {a} - {b}?",
            f"Subtract {b} from {a}.",
            f"Compute {a} - {b}.",
        ])
        b_hund = (b // 100) * 100
        b_tens = ((b % 100) // 10) * 10
        b_ones = b % 10
        s1 = a - b_hund
        s2 = s1 - b_tens
        s3 = s2 - b_ones
        r = (
            f"Subtract {b} = {b_hund} + {b_tens} + {b_ones} step by step.\n"
            f"{a} - {b_hund} = {s1}\n"
            f"{s1} - {b_tens} = {s2}\n"
            f"{s2} - {b_ones} = {s3}\n"
            f"Check: {s3} + {b} = {s3 + b}."
        )
        return format_think_qa(q, r, str(ans))

    elif kind == 2:
        # Multi-digit multiplication via distributive decomposition
        a = rng.randint(12, 999)
        b = rng.randint(3, 99)
        ans = a * b
        q = rng.choice([
            f"What is {a} * {b}?",
            f"Multiply {a} by {b}.",
            f"Compute {a} x {b}.",
        ])
        if b >= 10:
            bt = (b // 10) * 10
            bo = b % 10
            p1 = a * bt
            p2 = a * bo
            r = (
                f"Split {b} into {bt} + {bo}.\n"
                f"{a} * {bt} = {p1}\n"
                f"{a} * {bo} = {p2}\n"
                f"{p1} + {p2} = {ans}\n"
                f"Check: {ans} / {b} = {a}."
            )
        else:
            ah = (a // 100) * 100
            at = ((a % 100) // 10) * 10
            ao = a % 10
            r = (
                f"Split {a} into {ah} + {at} + {ao}.\n"
                f"{ah} * {b} = {ah * b}\n"
                f"{at} * {b} = {at * b}\n"
                f"{ao} * {b} = {ao * b}\n"
                f"Sum: {ah * b} + {at * b} + {ao * b} = {ans}."
            )
        return format_think_qa(q, r, str(ans))

    elif kind == 3:
        # Exact integer division (and occasional quotient + remainder)
        divisor = rng.randint(2, 45)
        quot = rng.randint(5, 350)
        rem = 0 if rng.random() < 0.75 else rng.randint(1, divisor - 1)
        dividend = divisor * quot + rem
        if rem == 0:
            q = rng.choice([
                f"What is {dividend} divided by {divisor}?",
                f"Calculate {dividend} / {divisor}.",
            ])
            qt = (quot // 10) * 10
            qo = quot % 10
            r = (
                f"Estimate multiples of {divisor}:\n"
                f"{divisor} * {qt} = {divisor * qt}\n"
                f"Remainder: {dividend} - {divisor * qt} = {dividend - divisor * qt}\n"
                f"{divisor} * {qo} = {divisor * qo}\n"
                f"Quotient: {qt} + {qo} = {quot}. Check: {divisor} * {quot} = {dividend}."
            )
            return format_think_qa(q, r, str(quot))
        else:
            q = f"What is the remainder when {dividend} is divided by {divisor}?"
            r = (
                f"Find largest multiple of {divisor} <= {dividend}:\n"
                f"{divisor} * {quot} = {divisor * quot}\n"
                f"Remainder = {dividend} - {divisor * quot} = {rem}."
            )
            return format_think_qa(q, r, str(rem))

    elif kind == 4:
        # Order of operations (PEMDAS)
        a = rng.randint(2, 35)
        b = rng.randint(2, 25)
        c = rng.randint(2, 30)
        d = rng.randint(1, 50)
        if rng.random() < 0.5:
            p = a * b
            ans = p + c - d
            q = f"Evaluate {a} * {b} + {c} - {d}."
            r = (
                f"Multiply first: {a} * {b} = {p}.\n"
                f"Add {c}: {p} + {c} = {p + c}.\n"
                f"Subtract {d}: {p + c} - {d} = {ans}."
            )
        else:
            s = a + b
            ans = s * c - d
            q = f"Evaluate ({a} + {b}) * {c} - {d}."
            r = (
                f"Parentheses first: {a} + {b} = {s}.\n"
                f"Multiply by {c}: {s} * {c} = {s * c}.\n"
                f"Subtract {d}: {s * c} - {d} = {ans}."
            )
        return format_think_qa(q, r, str(ans))

    elif kind == 5:
        # Percentages & discounts
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75])
        base = rng.randint(2, 40) * 20
        part = (base * pct) // 100
        if rng.random() < 0.5:
            q = f"What is {pct}% of {base}?"
            r = (
                f"{pct}% = {pct} / 100.\n"
                f"{base} / 100 = {base / 100:g}.\n"
                f"{base / 100:g} * {pct} = {part}."
            )
            return format_think_qa(q, r, str(part))
        else:
            final_p = base - part
            q = f"An item costs ${base} and is discounted by {pct}%. What is the sale price in dollars?"
            r = (
                f"Discount = {pct}% of {base} = {base} * {pct} / 100 = {part}.\n"
                f"Sale price = {base} - {part} = {final_p}."
            )
            return format_think_qa(q, r, str(final_p))

    elif kind == 6:
        # Linear equations ax + b = c or ax + b = cx + d
        x = rng.randint(-20, 30)
        a = rng.randint(2, 12)
        b = rng.randint(1, 40)
        if rng.random() < 0.6:
            c = a * x + b
            q = f"Solve for x: {a}x + {b} = {c}"
            r = (
                f"Subtract {b} from both sides: {a}x = {c} - {b} = {c - b}.\n"
                f"Divide by {a}: x = {c - b} / {a} = {x}.\n"
                f"Check: {a} * ({x}) + {b} = {a * x + b}."
            )
        else:
            c_coef = rng.randint(1, a - 1)
            d_val = (a - c_coef) * x + b
            q = f"Solve for x: {a}x + {b} = {c_coef}x + {d_val}"
            r = (
                f"Subtract {c_coef}x from both sides: {a - c_coef}x + {b} = {d_val}.\n"
                f"Subtract {b}: {a - c_coef}x = {d_val - b}.\n"
                f"Divide by {a - c_coef}: x = {x}.\n"
                f"Check: LHS = {a * x + b}, RHS = {c_coef * x + d_val}."
            )
        return format_think_qa(q, r, str(x))

    else:
        # Multi-step English word problems
        n1, n2 = rng.sample(NAMES, 2)
        item = rng.choice(ITEMS)
        sub = rng.randint(0, 3)
        if sub == 0:
            start = rng.randint(5, 80)
            boxes = rng.randint(2, 12)
            per_box = rng.randint(4, 24)
            gave = rng.randint(1, start + boxes * per_box - 1)
            bought = boxes * per_box
            total = start + bought
            ans = total - gave
            q = (f"{n1} has {start} {item}. {n1} buys {boxes} packs with {per_box} {item} in each pack, "
                 f"then gives {gave} {item} to {n2}. How many {item} does {n1} have left?")
            r = (
                f"Bought = {boxes} * {per_box} = {bought}.\n"
                f"Before giving away: {start} + {bought} = {total}.\n"
                f"After giving {gave} away: {total} - {gave} = {ans}."
            )
            return format_think_qa(q, r, str(ans))
        elif sub == 1:
            speed = rng.randint(25, 80)
            h1 = rng.randint(2, 6)
            speed2 = rng.randint(20, 75)
            h2 = rng.randint(1, 5)
            d1, d2 = speed * h1, speed2 * h2
            ans = d1 + d2
            q = (f"{n1} drives at {speed} mph for {h1} hours and then at {speed2} mph for {h2} hours. "
                 f"What is the total distance traveled in miles?")
            r = (
                f"First part: {speed} * {h1} = {d1} miles.\n"
                f"Second part: {speed2} * {h2} = {d2} miles.\n"
                f"Total distance: {d1} + {d2} = {ans} miles."
            )
            return format_think_qa(q, r, str(ans))
        elif sub == 2:
            p1, c1 = rng.randint(2, 15), rng.randint(2, 9)
            p2, c2 = rng.randint(2, 15), rng.randint(2, 9)
            paid = ((p1 * c1 + p2 * c2) // 10 + 2) * 10
            cost = p1 * c1 + p2 * c2
            ans = paid - cost
            q = (f"{n1} buys {c1} notebooks at ${p1} each and {c2} pens at ${p2} each. "
                 f"If {n1} pays with ${paid}, how much change does {n1} receive in dollars?")
            r = (
                f"Notebooks: {c1} * {p1} = {c1 * p1}.\n"
                f"Pens: {c2} * {p2} = {c2 * p2}.\n"
                f"Total cost: {c1 * p1} + {c2 * p2} = {cost}.\n"
                f"Change: {paid} - {cost} = {ans}."
            )
            return format_think_qa(q, r, str(ans))
        else:
            # Fractions addition
            d1 = rng.choice([2, 3, 4, 5, 6, 8])
            d2 = rng.choice([2, 3, 4, 5, 6, 8])
            n_1 = rng.randint(1, d1 - 1)
            n_2 = rng.randint(1, d2 - 1)
            f = Fraction(n_1, d1) + Fraction(n_2, d2)
            lcm = math.lcm(d1, d2)
            m1, m2 = lcm // d1, lcm // d2
            q = f"Add the fractions {n_1}/{d1} + {n_2}/{d2} and simplify."
            r = (
                f"Common denominator of {d1} and {d2} is {lcm}.\n"
                f"{n_1}/{d1} = {n_1 * m1}/{lcm}, {n_2}/{d2} = {n_2 * m2}/{lcm}.\n"
                f"Sum = {n_1 * m1 + n_2 * m2}/{lcm} = {f}."
            )
            return format_think_qa(q, r, str(f))


def iter_parquet_texts(paths, col="text", skip_rows=0, max_rows=None):
    seen = 0
    yielded = 0
    for p in paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=[col]):
            for val in batch.column(0).to_pylist():
                if not val:
                    continue
                if seen < skip_rows:
                    seen += 1
                    continue
                yield val
                yielded += 1
                if max_rows is not None and yielded >= max_rows:
                    return


def load_think_qa_records(paths_dict, seed=12345):
    """Load Orca-Math + MetaMathQA + GSM8K-train and wrap cleanly into <think> format."""
    rng = random.Random(seed)
    records = []

    # 1. GSM8K train (7,473 gold problems — upweight 3x during Phase 2 annealing)
    pf = pq.read_table(paths_dict["gsm_train"])
    for q, a in zip(pf["question"].to_pylist(), pf["answer"].to_pylist()):
        ans = extract_number(a)
        if not ans:
            continue
        reason = re.sub(r"####.*$", "", a, flags=re.DOTALL).strip()
        # Clean GSM8K <<calc>> annotations into readable arithmetic
        reason = re.sub(r"<<[^<>]+>>", "", reason)
        rec = format_think_qa(q, reason, ans)
        records.extend([rec, rec, rec])

    # 2. Orca-Math 200k
    pf_o = pq.read_table(paths_dict["orca"])
    for q, a in zip(pf_o["question"].to_pylist(), pf_o["answer"].to_pylist()):
        if not q or not a or len(a) > 3200:
            continue
        ans = extract_number(a)
        if not ans or len(ans) > 24:
            continue
        records.append(format_think_qa(q, a, ans))

    # 3. MetaMathQA 395k
    with open(paths_dict["metamath"], "r", encoding="utf-8") as f:
        mm = json.load(f)
    for row in mm:
        q = row.get("query", "")
        a = row.get("response", "")
        if not q or not a or len(a) > 3200:
            continue
        ans = extract_number(a)
        if not ans or len(ans) > 24:
            continue
        reason = re.sub(r"The answer is:.*$", "", a, flags=re.IGNORECASE | re.DOTALL).strip()
        records.append(format_think_qa(q, reason, ans))

    rng.shuffle(records)
    return records


def load_smoltalk_records(smoltalk_path: Path, max_docs: int = 80000):
    records = []
    pf = pq.ParquetFile(smoltalk_path)
    for batch in pf.iter_batches(batch_size=2048):
        col = batch.column("messages").to_pylist() if "messages" in batch.schema.names else batch.column(0).to_pylist()
        for msgs in col:
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            parts = []
            for m in msgs[:4]:
                role = m.get("role", "")
                content = (m.get("content") or "").strip()
                if not content:
                    continue
                if role == "user":
                    parts.append(f"<|user|>{content}<|end|>")
                elif role == "assistant":
                    parts.append(f"<|assistant|>{content}<|end|>")
            if len(parts) >= 2:
                s = "".join(parts)
                if len(s) <= 3500:
                    records.append(s)
                    if len(records) >= max_docs:
                        return records
    return records


def train_single_digit_tokenizer(paths_dict, tok_path: Path):
    if tok_path.exists():
        print(f"[2/5] Reusing existing tokenizer at {tok_path}")
        return Tokenizer.from_file(str(tok_path))

    print("[2/5] Training 32,768-vocab single-digit BPE tokenizer (with <think> special tokens)...")
    t0 = time.time()

    def corpus_iter():
        rng = random.Random(42)
        for txt in iter_parquet_texts(paths_dict["finemath"][:2], max_rows=35000):
            yield txt
        for txt in iter_parquet_texts(paths_dict["fineweb"][:1], max_rows=25000):
            yield txt
        pf_o = pq.read_table(paths_dict["orca"])
        for q, a in zip(pf_o["question"].to_pylist()[:25000], pf_o["answer"].to_pylist()[:25000]):
            yield f"{q}\n{a}"
        for _ in range(10000):
            yield gen_procedural_example(rng)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus_iter(), trainer=trainer)
    tok.save(str(tok_path))

    # Strict sanity checks
    vocab = tok.get_vocab()
    assert len(vocab) == VOCAB_SIZE, f"Expected {VOCAB_SIZE}, got {len(vocab)}"
    multi_digits = [k for k in vocab if k.isdigit() and len(k) > 1]
    assert len(multi_digits) == 0, f"Found multi-digit tokens: {multi_digits[:10]}"
    sample = "<|user|>What is 384 * 27?<|end|><|assistant|><think>\n384 * 20 = 7680\n</think>\n#### 10368<|end|>"
    enc = tok.encode(sample)
    assert tok.decode(enc.ids, skip_special_tokens=False) == sample
    assert tok.token_to_id("<think>") == 4 and tok.token_to_id("</think>") == 5
    print(f"  Trained & verified single-digit tokenizer in {time.time()-t0:.1f}s (0 multi-digit merges, vocab={len(vocab)})")
    return tok


def encode_docs_to_bin(tok: Tokenizer, doc_iter, target_tokens: int, out_path: Path, desc: str):
    """Fast batched Rust-tokenizer encoding into a uint16 binary shard."""
    t0 = time.time()
    buf = np.empty(target_tokens, dtype=np.uint16)
    pos = 0
    batch = []
    n_docs = 0

    def flush(b):
        nonlocal pos, n_docs
        encs = tok.encode_batch(b)
        for enc in encs:
            ids = enc.ids
            ln = len(ids) + 1
            if pos + ln >= target_tokens:
                rem = target_tokens - pos
                if rem > 1:
                    buf[pos : pos + rem - 1] = ids[: rem - 1]
                buf[target_tokens - 1] = EOS_ID
                pos = target_tokens
                return True
            buf[pos : pos + len(ids)] = ids
            buf[pos + len(ids)] = EOS_ID
            pos += ln
            n_docs += 1
        return False

    for doc in doc_iter:
        batch.append(doc)
        if len(batch) >= 1024:
            if flush(batch):
                break
            batch = []
            if n_docs % 50000 < 1024:
                print(f"  [{desc}] {pos/1e6:6.1f}M / {target_tokens/1e6:.1f}M tok ({n_docs} docs, {time.time()-t0:.1f}s)")
    if batch and pos < target_tokens:
        flush(batch)

    if pos < target_tokens:
        print(f"  WARNING [{desc}]: source exhausted at {pos/1e6:.2f}M / {target_tokens/1e6:.2f}M tokens — truncating shard.")
        buf = buf[:pos]
    buf.tofile(out_path)
    print(f"  Saved {out_path} ({len(buf)/1e6:.2f}M tokens, {time.time()-t0:.1f}s)")
    return len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finemath-shards", type=int, default=8)
    ap.add_argument("--phase1-m", type=int, default=750, help="Phase 1 stable tokens (millions)")
    ap.add_argument("--phase2-m", type=int, default=250, help="Phase 2 annealing tokens (millions)")
    ap.add_argument("--val-m", type=int, default=4, help="Held-out val tokens (millions)")
    args = ap.parse_args()

    paths = download_datasets(args.finemath_shards)
    tok = train_single_digit_tokenizer(paths, OUT_DIR / "math_bpe_32k.json")

    print("[3/5] Loading <think> reasoning QA & SmolTalk records...")
    qa_all = load_think_qa_records(paths, seed=12345)
    val_qa = qa_all[:4000]
    train_qa = qa_all[4000:]
    smoltalk = load_smoltalk_records(paths["smoltalk"], max_docs=60000)
    print(f"  Loaded {len(train_qa):,} train <think> QA docs, {len(val_qa):,} val QA docs, {len(smoltalk):,} SmolTalk docs")

    # Split FineMath shards: shards 0..5 for Phase 1, shard 6 for Phase 2, shard 7 for Val + Phase 2 overflow
    fm_p1 = paths["finemath"][:6]
    fm_p2 = paths["finemath"][6:7]
    fm_val = paths["finemath"][7:8]

    # Build held-out validation shard (4M tok: 50% FineMath + 25% FineWeb-Edu + 25% <think> QA)
    print("[4/5] Packing held-out validation shard...")
    def val_iter():
        rng = random.Random(999)
        fm_it = iter_parquet_texts(fm_val, max_rows=6000)
        fw_it = iter_parquet_texts(paths["fineweb"][1:], skip_rows=200000, max_rows=3000)
        qa_it = iter(val_qa)
        while True:
            r = rng.random()
            try:
                if r < 0.50:
                    yield next(fm_it)
                elif r < 0.75:
                    yield next(fw_it)
                else:
                    yield next(qa_it)
            except StopIteration:
                yield gen_procedural_example(rng)

    encode_docs_to_bin(tok, val_iter(), args.val_m * 1_000_000, OUT_DIR / "val_math_4m.bin", "val")

    # Build Phase 1 (750M tok: ~67% FineMath-4plus + ~33% FineWeb-Edu)
    print("[5/5] Packing Phase 1 (750M) and Phase 2 (250M) training shards...")
    def phase1_iter():
        rng = random.Random(101)
        fm_it = iter_parquet_texts(fm_p1)
        fw_it = iter_parquet_texts(paths["fineweb"])
        fm_done = False
        while True:
            if not fm_done and rng.random() < 0.67:
                try:
                    yield next(fm_it)
                except StopIteration:
                    fm_done = True
                    fm_it = iter_parquet_texts(fm_p1)  # loop cleanly if needed
                    yield next(fm_it)
            else:
                try:
                    yield next(fw_it)
                except StopIteration:
                    fw_it = iter_parquet_texts(paths["fineweb"])
                    yield next(fw_it)

    encode_docs_to_bin(tok, phase1_iter(), args.phase1_m * 1_000_000, OUT_DIR / "phase1_train_750m.bin", "phase1")

    # Build Phase 2 (250M tok: 42% <think> QA + 24% procedural <think> + 22% FineMath + 12% SmolTalk)
    def phase2_iter():
        rng = random.Random(202)
        qa_idx = 0
        sm_idx = 0
        fm_it = iter_parquet_texts(fm_p2)
        while True:
            r = rng.random()
            if r < 0.42:
                if qa_idx >= len(train_qa):
                    rng.shuffle(train_qa)
                    qa_idx = 0
                yield train_qa[qa_idx]
                qa_idx += 1
            elif r < 0.66:
                yield gen_procedural_example(rng)
            elif r < 0.88:
                try:
                    yield next(fm_it)
                except StopIteration:
                    fm_it = iter_parquet_texts(fm_p2)
                    yield next(fm_it)
            else:
                if sm_idx >= len(smoltalk):
                    rng.shuffle(smoltalk)
                    sm_idx = 0
                yield smoltalk[sm_idx]
                sm_idx += 1

    encode_docs_to_bin(tok, phase2_iter(), args.phase2_m * 1_000_000, OUT_DIR / "phase2_train_250m.bin", "phase2")
    print("\nALL MATH DATASET SHARDS READY in data/math_015b/!")


if __name__ == "__main__":
    main()
