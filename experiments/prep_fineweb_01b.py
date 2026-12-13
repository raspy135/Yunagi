"""Train a clean 32,768-vocab ByteLevel BPE tokenizer on FineWeb-Edu shard 0 and encode 150M train + 2M val tokens."""
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PARQUET = DATA_DIR / "fineweb_edu" / "000_00000.parquet"
TOK_PATH = DATA_DIR / "bpe_32k.json"
TRAIN_BIN = DATA_DIR / "fw_train_150m.bin"
VAL_BIN = DATA_DIR / "fw_val_2m.bin"

TARGET_TRAIN = 150_000_000
TARGET_VAL = 2_000_000


def main():
    t0 = time.time()
    pf = pq.ParquetFile(PARQUET)
    print(f"Opened {PARQUET.name}: {pf.metadata.num_rows:,} docs, {pf.metadata.num_row_groups} row groups", flush=True)

    # 1. Train 32,768 ByteLevel BPE on first ~40K docs (~40M chars, ~10s in Rust!)
    if not TOK_PATH.exists():
        print("Training 32,768-vocab ByteLevel BPE tokenizer...", flush=True)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=32768,
            min_frequency=3,
            special_tokens=["<eos>", "<pad>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        def sample_iter():
            seen = 0
            for rg in range(pf.metadata.num_row_groups):
                texts = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
                for s in texts:
                    if s:
                        yield s
                        seen += 1
                        if seen >= 40_000:
                            return

        tok.train_from_iterator(sample_iter(), trainer=trainer)
        tok.save(str(TOK_PATH))
        print(f"Saved tokenizer {TOK_PATH.name} (V={tok.get_vocab_size()}) in {time.time()-t0:.1f}s", flush=True)
    else:
        tok = Tokenizer.from_file(str(TOK_PATH))

    eos_id = tok.token_to_id("<eos>")
    print(f"Encoding {TARGET_VAL:,} val + {TARGET_TRAIN:,} train tokens (eos_id={eos_id})...", flush=True)

    val_chunks = []
    val_cnt = 0
    tr_chunks = []
    tr_cnt = 0

    t1 = time.time()
    for rg in range(pf.metadata.num_row_groups):
        texts = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
        # Batch encode in Rust threads!
        for b0 in range(0, len(texts), 2048):
            batch = [s for s in texts[b0 : b0 + 2048] if s]
            encs = tok.encode_batch(batch)
            ids_list = []
            for e in encs:
                ids_list.extend(e.ids)
                ids_list.append(eos_id)
            arr = np.asarray(ids_list, dtype=np.uint16)
            if val_cnt < TARGET_VAL:
                need = TARGET_VAL - val_cnt
                val_chunks.append(arr[:need])
                val_cnt += min(need, len(arr))
                rem = arr[need:]
            else:
                rem = arr
            if len(rem) > 0 and tr_cnt < TARGET_TRAIN:
                need = TARGET_TRAIN - tr_cnt
                tr_chunks.append(rem[:need])
                tr_cnt += min(need, len(rem))
            if tr_cnt >= TARGET_TRAIN:
                break
        if (rg + 1) % 2 == 0 or tr_cnt >= TARGET_TRAIN:
            print(f"  rg={rg+1}/{pf.metadata.num_row_groups} | val={val_cnt:,} | train={tr_cnt:,} ({time.time()-t1:.1f}s)", flush=True)
        if tr_cnt >= TARGET_TRAIN:
            break

    val_arr = np.concatenate(val_chunks)
    tr_arr = np.concatenate(tr_chunks)
    val_arr.tofile(VAL_BIN)
    tr_arr.tofile(TRAIN_BIN)
    print(
        f"DONE in {time.time()-t0:.1f}s | {VAL_BIN.name}={len(val_arr):,} tok ({VAL_BIN.stat().st_size/1e6:.1f} MB) | "
        f"{TRAIN_BIN.name}={len(tr_arr):,} tok ({TRAIN_BIN.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )
    # Sanity decode first 40 val tokens
    print("Val sample:", repr(tok.decode(val_arr[:40].tolist())), flush=True)


if __name__ == "__main__":
    main()
