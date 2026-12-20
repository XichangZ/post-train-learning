# paired_eval_check.py —— 复算 524K 固定验证集上的配对差值显著性
import math
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from data import TokenData
from model import nanoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

ds = TokenData(block_size=512)
rng = random.Random(2026)
n_val = len(ds.val)
batches = []
for _ in range(256):
    starts = [rng.randrange(0, n_val - 513) for _ in range(4)]
    chunks = [np.asarray(ds.val.get(i, 513)) for i in starts]
    x = np.stack([c[:-1] for c in chunks]).astype(np.int64)
    y = np.stack([c[1:] for c in chunks]).astype(np.int64)
    batches.append((torch.from_numpy(x), torch.from_numpy(y)))


def eval_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = nanoModel(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in batches:
            xb = xb.to(device)
            yb = yb.to(device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss = model(xb, yb)
            losses.append(float(loss.item()))
    del model, ck
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.asarray(losses)


g = eval_ckpt(os.path.join(ROOT, "datasets", "GELU", "ckpt.pt"))
d = eval_ckpt(os.path.join(ROOT, "datasets", "pure_DN", "ckpt.pt"))
diff = d - g
n = len(diff)
mean_diff = float(diff.mean())
sd = float(diff.std(ddof=1))
se = sd / math.sqrt(n)
t = mean_diff / se
# 双侧 p 值（正态近似）
p = math.erfc(abs(t) / math.sqrt(2.0))
print(f"GELU: {g.mean():.6f} | pure_DN: {d.mean():.6f}")
print(f"paired diff: {mean_diff:+.6f} | sd {sd:.6f} | se {se:.6f} | t {t:.2f} | p {p:.3g}")
print(f"batches where pure_DN < GELU: {(diff < 0).sum()} / {n}")
