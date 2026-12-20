# build_doc_index.py —— 文档级 train/val 划分（C 方案）
#
# 思路:
#   1. 扫一遍分片，找所有 EOT(50256) 的位置 —— 那就是每篇文档的末尾
#   2. 反推出每篇文档的 [start, end)
#   3. 随机抽 VAL_RATIO 的文档作为 val
#   4. val 文档的 token 抄成独立的 val.bin，训练时完全不碰
#   5. train 文档按 "连续出现的" 合并成长段，训练时只在段内随机取样
#      —— 段内全是 train 文档，所以样本不会跨进 val
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from data import TokenStream  # noqa: E402

D = os.path.join(_ROOT, "datasets", "tokens_gpt2_50257")
VAL_RATIO = 0.01
SEED = 1234


def to_segments(starts, ends, mask):
    """把 mask 为 True 的相邻文档合并成 [lo, hi) 段。"""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    brk = np.flatnonzero(np.diff(idx) != 1) + 1
    first = np.concatenate(([0], brk))
    last = np.concatenate((brk - 1, [len(idx) - 1]))
    return np.stack([starts[idx[first]], ends[idx[last]]], axis=1).astype(np.int64)


def main():
    meta = json.load(open(os.path.join(D, "meta.json"), encoding="utf-8"))
    shard_tokens = meta["shard_tokens"]

    # 1. 找所有 EOT 的位置
    parts = []
    total = 0
    for s in meta["shards"]:
        p = os.path.join(D, s["name"])
        mm = np.memmap(p, dtype="<u2", mode="r")
        parts.append(np.flatnonzero(mm == meta["eot"]).astype(np.int64) + total)
        total += len(mm)
        del mm
    eot = np.concatenate(parts)
    print("documents: %d | tokens: %d" % (len(eot), total))
    assert len(eot) == meta["num_docs"], "EOT 数量与 meta.json 的 num_docs 不符"

    # 2. 每篇文档的区间 [start, end)
    starts = np.empty(len(eot), dtype=np.int64)
    starts[0] = 0
    starts[1:] = eot[:-1] + 1
    ends = eot + 1

    # 3. 随机抽文档做 val
    rng = np.random.default_rng(SEED)
    is_val = rng.random(len(eot)) < VAL_RATIO
    print("val docs: %d / %d (%.3f%%)"
          % (is_val.sum(), len(eot), 100.0 * is_val.mean()))

    train_segs = to_segments(starts, ends, ~is_val)
    val_segs = to_segments(starts, ends, is_val)

    # 4. val 文档的 token 抄成独立文件
    paths = [os.path.join(D, s["name"]) for s in meta["shards"]]
    stream = TokenStream(paths, shard_tokens)
    n_val = int((val_segs[:, 1] - val_segs[:, 0]).sum())
    val_arr = np.empty(n_val, dtype="<u2")
    pos = 0
    for lo, hi in val_segs:
        n = int(hi - lo)
        val_arr[pos:pos + n] = stream.get(int(lo), n)
        pos += n
    val_path = os.path.join(D, "val.bin")
    val_arr.tofile(val_path)
    print("val.bin: %d tokens (%.1f MB)" % (n_val, n_val * 2 / 1e6))

    # 5. 存划分
    np.savez(os.path.join(D, "docsplit.npz"),
             train=train_segs, val=val_segs,
             seed=SEED, val_ratio=VAL_RATIO)

    lens = train_segs[:, 1] - train_segs[:, 0]
    print("train segments: %d | min %d | median %d | max %d | tokens %d"
          % (len(lens), lens.min(), int(np.median(lens)), lens.max(), int(lens.sum())))
    short = lens <= 256
    print("segments too short (<=256 tok): %d | tokens lost: %d (%.4f%%)"
          % (short.sum(), int(lens[short].sum()),
             100.0 * lens[short].sum() / max(total, 1)))


if __name__ == "__main__":
    main()
