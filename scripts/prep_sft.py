"""Prepare assistant-only loss-masked SFT shards (.bin + .bin.mask) for Yunagi --sft.

Each conversation is formatted as:
    User: <msg>\nAssistant: <reply>\nUser: <msg>\nAssistant: <reply><eos>

Mask bytes (1 byte per token):
    0 = ignore (-100): User turns, 'Assistant:' role prefix, and <pad>
    1 = train: Assistant reply tokens + trailing newline / <eos>

Conversations are packed into fixed seq_len-aligned blocks (plus 1 trailing pad token for
next-token shift) so every sequence begins cleanly on a conversation boundary.
"""
import argparse
import json
import os
import numpy as np
from tokenizers import Tokenizer


def pack_jsonl(jsonl_path: str, out_bin: str, tok: Tokenizer, seq_len: int = 512):
    eos_id = tok.token_to_id("<eos>")
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = eos_id

    nl_ids = tok.encode("\n").ids
    blocks_tok = []
    blocks_msk = []
    cur_t = []
    cur_m = []
    n_conv = 0
    n_trunc = 0

    def flush_block():
        nonlocal cur_t, cur_m
        if not cur_t:
            return
        need = seq_len - len(cur_t)
        if need > 0:
            cur_t.extend([pad_id] * need)
            cur_m.extend([0] * need)
        blocks_tok.extend(cur_t[:seq_len])
        blocks_msk.extend(cur_m[:seq_len])
        cur_t = []
        cur_m = []

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)
            if isinstance(msgs, dict) and "messages" in msgs:
                msgs = msgs["messages"]
            conv_t = []
            conv_m = []
            for mi, m in enumerate(msgs):
                role = m["role"]
                content = m["content"].strip()
                if mi > 0:
                    prev_is_asst = msgs[mi - 1]["role"] == "assistant"
                    conv_t.extend(nl_ids)
                    # Learn to emit newline at the end of an assistant turn before the next User:
                    conv_m.extend([1 if prev_is_asst else 0] * len(nl_ids))
                if role == "assistant":
                    pfx = tok.encode("Assistant:").ids
                    rep = tok.encode(" " + content).ids
                    conv_t.extend(pfx)
                    conv_m.extend([0] * len(pfx))
                    conv_t.extend(rep)
                    conv_m.extend([1] * len(rep))
                else:
                    role_lbl = "User" if role == "user" else "System"
                    usr = tok.encode(f"{role_lbl}: {content}").ids
                    conv_t.extend(usr)
                    conv_m.extend([0] * len(usr))
            conv_t.append(eos_id)
            conv_m.append(1)  # Train model to emit <eos> at end of assistant reply!

            if len(conv_t) > seq_len:
                conv_t = conv_t[:seq_len]
                conv_m = conv_m[:seq_len]
                n_trunc += 1
            if len(cur_t) + len(conv_t) > seq_len:
                flush_block()
            cur_t.extend(conv_t)
            cur_m.extend(conv_m)
            n_conv += 1

    flush_block()
    # Add 1 extra pad token so s + seq_len + 1 is always in-bounds for the final block
    blocks_tok.append(pad_id)
    blocks_msk.append(0)

    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    arr_t = np.array(blocks_tok, dtype=np.uint16)
    arr_m = np.array(blocks_msk, dtype=np.uint8)
    arr_t.tofile(out_bin)
    arr_m.tofile(out_bin + ".mask")
    active = int(arr_m.sum())
    n_blk = (len(arr_t) - 1) // seq_len
    print(
        f"Wrote {out_bin} (+ .mask): {n_conv} chats -> {n_blk} packed blocks "
        f"({len(arr_t):,} tok, {active:,} = {100.0*active/len(arr_t):.1f}% assistant targets, {n_trunc} truncated)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="data/bpe_32k.json")
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tok)
    pack_jsonl(args.jsonl, args.out, tok, args.seq_len)


if __name__ == "__main__":
    main()
