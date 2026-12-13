"""Prepare deterministic tokenized WikiText-2 (train/val) from local HF cache (zero val leakage)."""
import collections
import json
import pathlib
import re
import numpy as np
import pyarrow.parquet as pq

OUT = pathlib.Path(r"C:\Users\raspb\git\tsuki-pretrain\data")
OUT.mkdir(parents=True, exist_ok=True)
WT_ROOT = next(pathlib.Path(r"C:\Users\raspb\.cache\huggingface\hub\datasets--Salesforce--wikitext").rglob("wikitext-2-raw-v1"))

TOK_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def tokenize_rows(path: pathlib.Path) -> list[str]:
    tbl = pq.read_table(path)
    toks = []
    for txt in tbl["text"].to_pylist():
        if not txt or not txt.strip():
            continue
        toks.extend(TOK_RE.findall(txt))
        toks.append("<eos>")
    return toks


def main():
    tr_toks = tokenize_rows(WT_ROOT / "train-00000-of-00001.parquet")
    va_toks = tokenize_rows(WT_ROOT / "validation-00000-of-00001.parquet")
    cnt = collections.Counter(tr_toks)
    # Vocab size 8192 (0=<unk>, 1=<eos>, 2..8191=top frequent tokens from train ONLY)
    vocab = ["<unk>", "<eos>"] + [w for w, _ in cnt.most_common(8190) if w not in ("<unk>", "<eos>")]
    vocab = vocab[:8192]
    stoi = {w: i for i, w in enumerate(vocab)}
    tr_ids = np.array([stoi.get(w, 0) for w in tr_toks], dtype=np.int32)
    va_ids = np.array([stoi.get(w, 0) for w in va_toks], dtype=np.int32)
    np.save(OUT / "wt2_train.npy", tr_ids)
    np.save(OUT / "wt2_val.npy", va_ids)
    (OUT / "wt2_vocab.json").write_text(json.dumps({"vocab_size": len(vocab), "top20": vocab[:20]}), encoding="utf-8")
    unk_tr = float((tr_ids == 0).mean() * 100)
    unk_va = float((va_ids == 0).mean() * 100)
    print(f"Saved wt2_train={len(tr_ids):,} tok (unk={unk_tr:.1f}%), wt2_val={len(va_ids):,} tok (unk={unk_va:.1f}%), V={len(vocab)}")


if __name__ == "__main__":
    main()
