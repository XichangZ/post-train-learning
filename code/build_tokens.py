# build_tokens.py —— 把 jsonl 语料编码成 uint16 分片
#
# 用法:
#   python code\build_tokens.py --limit 50000      # 先小规模验证
#   python code\build_tokens.py                    # 全量
#
# 产出: datasets\tokens_gpt2_50257\gpt2_000.bin ... + meta.json
import argparse
import json
import os
import sys
import time
from array import array

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "libs"))

import tokenizer

SRC = os.path.join(_ROOT, "datasets", "tinybrain-pretrain-corpus-2b",
                   "tinybrain_pretrain.jsonl")
OUT_DIR = os.path.join(_ROOT, "datasets", "tokens_gpt2_50257")
SRC_SHA256 = "ac3bd9855d350266e0f6df78034fc910695a7fcd1f357ee3d7bab459e9169cda"

SHARD_TOKENS = 1 << 27   # 每片 1.34 亿 token = 268 MB
BATCH_DOCS = 1000        # 每批编码多少篇


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 行，0=全部")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--src", default=SRC)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    buf = array("H")            # unsigned short，2 字节，够放 0..50256
    assert buf.itemsize == 2, "array('H') 不是 2 字节，平台不对"

    shard_idx = 0
    shards = []                 # [{name, tokens, bytes}, ...]
    total_tokens = 0
    num_docs = 0
    num_bytes = 0
    skipped = 0
    t0 = time.time()

    def flush(force=False):
        nonlocal buf, shard_idx
        while len(buf) >= SHARD_TOKENS or (force and len(buf) > 0):
            take = min(SHARD_TOKENS, len(buf))
            name = "gpt2_%03d.bin" % shard_idx
            path = os.path.join(args.out, name)
            with open(path, "wb") as f:
                buf[:take].tofile(f)
            shards.append({"name": name, "tokens": take,
                           "bytes": os.path.getsize(path)})
            del buf[:take]
            shard_idx += 1

    with open(args.src, "rb") as f:
        batch = []
        n_batches = 0
        for line_no, raw in enumerate(f, 1):
            if args.limit and line_no > args.limit:
                break
            try:
                row = json.loads(raw)
            except Exception:
                skipped += 1
                continue
            text = row.get("text") or ""
            if not text.strip():
                skipped += 1
                continue

            batch.append(text)
            num_bytes += len(text.encode("utf-8"))
            num_docs += 1

            if len(batch) >= BATCH_DOCS:
                for ids in tokenizer.tokenizerEncodingDocs(batch, num_threads=args.threads):
                    buf.extend(ids)
                    total_tokens += len(ids)
                batch.clear()
                flush()
                n_batches += 1

                if n_batches % 20 == 0:
                    el = time.time() - t0
                    rate = total_tokens / max(el, 1)
                    print("docs %9d | tokens %13d | %.2f M tok/s | %.1f min"
                          % (num_docs, total_tokens, rate / 1e6, el / 60), flush=True)

        # 收尾：最后不足一批的
        if batch:
            for ids in tokenizer.tokenizerEncodingDocs(batch, num_threads=args.threads):
                buf.extend(ids)
                total_tokens += len(ids)
        flush(force=True)

    meta = {
        "tokenizer": "gpt2_50257",
        "vocab_size": tokenizer.LENTH,
        "eot": tokenizer.EOT,
        "dtype": "uint16-le",
        "shard_tokens": SHARD_TOKENS,
        "num_shards": len(shards),
        "total_tokens": total_tokens,
        "num_docs": num_docs,
        "num_bytes_text": num_bytes,
        "skipped_rows": skipped,
        "avg_tokens_per_doc": round(total_tokens / max(num_docs, 1), 2),
        "chars_per_token": round(num_bytes / max(total_tokens, 1), 3),
        "source": os.path.basename(args.src),
        "source_sha256": SRC_SHA256,
        "limit": args.limit,
        "shards": shards,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n完成: %d 篇 / %d token / %d 片 / %.1fs"
          % (num_docs, total_tokens, len(shards), time.time() - t0))
    print("输出: %s" % args.out)


if __name__ == "__main__":
    main()
