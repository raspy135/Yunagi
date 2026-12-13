"""Tokenize FineWeb-Edu shards (000 + 001) into 1.0B uint16 train tokens + 4M val tokens using bpe_32k.json."""
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TOK_PATH = DATA_DIR / "bpe_32k.json"
SHARDS = [
    DATA_DIR / "fineweb_edu" / "000_00000.parquet",
    DATA_DIR / "fineweb_edu" / "001_00000.parquet",
]
OUT_TRAIN = DATA_DIR / "fw_train_1b.bin"
OUT_VAL = DATA_DIR / "fw_val_4m.bin"

TARGET_TRAIN = 1_000_000_000
TARGET_VAL = 4_000_000
BATCH_DOCS = 2048


def main():
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0
    print(f"Loaded tokenizer V={tok.get_vocab_size()}, eos_id={eos_id}", flush=True)

    train_f = open(OUT_TRAIN, "wb")
    val_f = open(OUT_VAL, "wb")
    n_train = 0
    n_val = 0
    n_docs = 0

    for shard in SHARDS:
        if not shard.exists():
            raise FileNotFoundError(f"Missing shard: {shard}")
        pf = pq.ParquetFile(shard)
        print(f"Streaming {shard.name} ({pf.metadata.num_rows:,} docs)...", flush=True)
        for batch in pf.iter_batches(batch_size=BATCH_DOCS, columns=["text"]):
            texts = [t for t in batch.column(0).to_pylist() if t]
            encs = tok.encode_batch(texts)
            flat = []
            for e in encs:
                flat.extend(e.ids)
                flat.append(eos_id)
            arr = np.asarray(flat, dtype=np.uint16)
            n_docs += len(texts)

            # First fill val (strictly disjoint prefix of shard 0), then train
            if n_val < TARGET_VAL:
                need = TARGET_VAL - n_val
                take = min(need, len(arr))
                val_f.write(arr[:take].tobytes())
                n_val += take
                arr = arr[take:]

            if len(arr) > 0 and n_train < TARGET_TRAIN:
                need = TARGET_TRAIN - n_train
                take = min(need, len(arr))
                train_f.write(arr[:take].tobytes())
                n_train += take

            if n_docs % 40960 == 0 or n_train >= TARGET_TRAIN:
                dt = time.time() - t0
                rate = (n_train + n_val) / max(dt, 1e-3) / 1e6
                print(
                    f"  docs={n_docs:7,d} | val={n_val/1e6:4.2f}M | train={n_train/1e6:6.1f}M / 1000.0M | "
                    f"{rate:.2f}M tok/s | {dt:.1f}s",
                    flush=True,
                )
            if n_train >= TARGET_TRAIN:
                break
        if n_train >= TARGET_TRAIN:
            break

    train_f.close()
    val_f.close()
    print(
        f"DONE in {time.time()-t0:.1f}s -> train={n_train:,} tok ({OUT_TRAIN.stat().st_size/1e9:.2f} GB), "
        f"val={n_val:,} tok ({OUT_VAL.stat().st_size/1e6:.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
