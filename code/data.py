# data.py —— 把 token 分片包装成可随机访问的 "token 流"
#
# 分片是等长的 uint16 文件，按文档顺序连续写入，
# 所以 N 个分片拼起来就是一条长 token 流。
# 这里只负责 "给定起点和长度，取一段" 和 train/val 划分，不含任何训练逻辑。
#
# 两种划分方式，自动选择:
#   1. docsplit.npz 存在  -> 文档级划分(C 方案): 按文档随机抽 val，val token
#      抄在独立的 val.bin 里，train 只在 "连续 train 文档" 组成的段内采样
#   2. 不存在             -> 退化: 从流尾部切一小段当 val
import json
import os
import random

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
DEFAULT_DIR = os.path.join(_ROOT, "datasets", "tokens_gpt2_50257")


class TokenStream:
    """N 个分片当成一条连续 token 流，支持跨片切片。"""

    def __init__(self, paths, shard_tokens):
        self.mm = [np.memmap(p, dtype="<u2", mode="r") for p in paths]
        self.shard_tokens = int(shard_tokens)
        self.total = sum(int(len(a)) for a in self.mm)

    def __len__(self):
        return self.total

    def get(self, start, length):
        """返回长度恒为 length 的 uint16 数组，可跨分片边界。"""
        if length <= 0:
            return np.empty(0, dtype=np.uint16)
        if start < 0 or start + length > self.total:
            raise IndexError("token range [%d, %d) out of [0, %d)"
                             % (start, start + length, self.total))

        i = start // self.shard_tokens
        off = start % self.shard_tokens
        first = self.mm[i]
        if off + length <= len(first):
            return first[off:off + length]

        # 跨片：先取第一片剩下的，再从后面几片的开头补
        parts = [first[off:]]
        rest = length - len(parts[0])
        j = i + 1
        while rest > 0:
            part = self.mm[j][:rest]
            parts.append(part)
            rest -= len(part)
            j += 1
        return np.concatenate(parts)


class Split:
    """stream 上的一个区间 [lo, hi)，对外表现为独立的 token 流。"""

    def __init__(self, stream, lo, hi, name):
        self.stream = stream
        self.lo = lo
        self.hi = hi
        self.name = name

    def __len__(self):
        return self.hi - self.lo

    def get(self, i, length):
        return self.stream.get(self.lo + i, length)

    def sample_start(self, block_size):
        """随机一个起点，保证 [start, start+block_size+1) 落在区间内。"""
        n = len(self)
        if n <= block_size + 1:
            raise ValueError("%s 只有 %d 个 token，不够 block_size=%d"
                             % (self.name, n, block_size))
        return random.randrange(0, n - block_size - 1)


class SegmentPicker:
    """在若干连续 token 段里按长度加权随机取样点（文档级划分用）。

    段内全是训练文档，所以从段内取出的样本不会跨进 val。
    加权保证每个 token 被选中的概率相同。
    """

    def __init__(self, stream, segments, name, min_span):
        segs = np.asarray(segments, dtype=np.int64).reshape(-1, 2)
        lens = segs[:, 1] - segs[:, 0]
        self.segs = segs[lens > min_span]
        if len(self.segs) == 0:
            raise ValueError("%s 没有长度 > %d 的段" % (name, min_span))
        self.lens = (self.segs[:, 1] - self.segs[:, 0]).astype(np.float64)
        self.cum = np.cumsum(self.lens)
        self.stream = stream
        self.name = name

    def __len__(self):
        return int(self.cum[-1])

    def get(self, i, length):
        return self.stream.get(i, length)

    def sample_start(self, block_size):
        r = random.random() * self.cum[-1]
        k = int(np.searchsorted(self.cum, r, side="right"))
        if k >= len(self.segs):
            k = len(self.segs) - 1
        lo = int(self.segs[k, 0])
        hi = int(self.segs[k, 1])
        return lo + random.randrange(0, hi - lo - block_size - 1)


class TokenData:
    """train / val 两条流。

    docsplit.npz 存在 -> 文档级划分，val 读 val.bin；
    否则 -> 从 train 流尾部切 val_ratio 当 val，两边不重叠。
    """

    def __init__(self, data_dir=DEFAULT_DIR, val_ratio=0.005, block_size=256):
        meta_path = os.path.join(data_dir, "meta.json")
        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)

        paths = []
        for s in self.meta["shards"]:
            p = os.path.join(data_dir, s["name"])
            if os.path.getsize(p) != s["tokens"] * 2:
                raise RuntimeError("分片大小与 meta.json 不符: %s" % p)
            paths.append(p)

        self.stream = TokenStream(paths, self.meta["shard_tokens"])
        total = len(self.stream)
        if total != self.meta["total_tokens"]:
            raise RuntimeError("分片总长 %d 与 meta.json 的 %d 不符"
                               % (total, self.meta["total_tokens"]))

        split_path = os.path.join(data_dir, "docsplit.npz")
        val_path = os.path.join(data_dir, "val.bin")
        if os.path.exists(split_path) and os.path.exists(val_path):
            z = np.load(split_path)
            self.train = SegmentPicker(self.stream, z["train"], "train",
                                       min_span=block_size + 1)
            n = os.path.getsize(val_path) // 2
            self.val = Split(TokenStream([val_path], n), 0, n, "val")
            # val.bin 里每个文档结尾都有一个 EOT，数一下就是文档数
            n_docs = int(np.count_nonzero(self.val.stream.mm[0] == self.meta["eot"]))
            self.val_source = ("doc-level split: %d docs in %d runs, %d tokens"
                               % (n_docs, len(z["val"]), n))
        else:
            n_val = max(int(total * val_ratio), 1 << 20)
            self.train = Split(self.stream, 0, total - n_val, "train")
            self.val = Split(self.stream, total - n_val, total, "val")
            self.val_source = "tail %.3f%% of stream" % (100.0 * n_val / total)

        self.train_tokens = len(self.train)
        self.val_tokens = len(self.val)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, _HERE)
    import tokenizer

    ds = TokenData()
    print("meta   : %s | vocab %d | total %d"
          % (ds.meta["tokenizer"], ds.meta["vocab_size"], ds.meta["total_tokens"]))
    print("train  : %d tokens" % ds.train_tokens)
    print("val    : %d tokens  (%s)" % (ds.val_tokens, ds.val_source))

    for name, sp in (("train", ds.train), ("val", ds.val)):
        i = sp.sample_start(256)
        chunk = sp.get(i, 257)
        print("%-5s start=%d dtype=%s len=%d" % (name, i, chunk.dtype, len(chunk)))
        print("      x: %r" % tokenizer.tokenizerDecoding(chunk[:-1])[:120])
        print("      y: %r" % tokenizer.tokenizerDecoding(chunk[1:])[:120])
