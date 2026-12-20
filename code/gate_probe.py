# gate_probe.py —— 观察 18 层 SignedDivNorm 的门 g = D/(D^2+1) 在真实验证数据上的行为
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data import TokenData
from model import nanoModel

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

ck = torch.load(os.path.join(HERE, "..", "datasets", "pure_DN", "ckpt.pt"),
                map_location="cpu", weights_only=False)
model = nanoModel(**ck["config"]).to(device)
model.load_state_dict(ck["model"])
model.eval()
print("params:", sum(p.numel() for p in model.parameters()) / 1e6, "M | step", ck["step"])
print("device:", device)

# 取 8 个固定验证 batch（与 eval 相同的 2026 随机流）
ds = TokenData(block_size=512)
rng = random.Random(2026)
n_val = len(ds.val)
batches = []
for _ in range(8):
    starts = [rng.randrange(0, n_val - 513) for _ in range(4)]
    chunks = [np.asarray(ds.val.get(i, 513)) for i in starts]
    x = np.stack([c[:-1] for c in chunks]).astype(np.int64)
    batches.append(torch.from_numpy(x))

L = len(model.blocks)
acc = [dict(n=0, s=0.0, ss=0.0, pos=0, mn=1e9, mx=-1e9,
            d_s=0.0, d_ss=0.0, d_mn=1e9, d_mx=-1e9,
            conv_ss=0.0, lr_ss=0.0, beta_abs=0.0,
            conv_abs=0.0, lr_abs=0.0, lr_gt=0,
            chan_sum=None, chan_pos=None, chan_n=0,
            pos_sum=None, pos_n=0,
            g_samp=[], d_samp=[]) for _ in range(L)]


def make_hook(l):
    def hook(module, inputs, output):
        x = inputs[0].detach()
        B, T, C = x.shape
        h = x.transpose(1, 2)
        e = h * h
        with torch.no_grad():
            conv = module.conv(e)[..., :T]
            lr = ((e.transpose(1, 2) @ module.V) @ module.U.T).transpose(1, 2)
            beta = module.beta.view(1, C, 1)
            D = conv + beta + lr
            g = D / (D * D + module.eps ** 2)

        a = acc[l]
        # 自检：用重算的 g 还原 module 的输出，确认与 forward 一致
        recon = (h * g).transpose(1, 2)
        chk = float((recon - output).abs().max().item())
        a["chk"] = max(a.get("chk", 0.0), chk)
        gf = g.reshape(-1).float()
        Df = D.reshape(-1).float()
        a["n"] += gf.numel()
        a["s"] += float(gf.sum().item())
        a["ss"] += float((gf * gf).sum().item())
        a["pos"] += int((gf > 0).sum().item())
        a["mn"] = min(a["mn"], float(gf.min().item()))
        a["mx"] = max(a["mx"], float(gf.max().item()))
        a["d_s"] += float(Df.sum().item())
        a["d_ss"] += float((Df * Df).sum().item())
        a["d_mn"] = min(a["d_mn"], float(Df.min().item()))
        a["d_mx"] = max(a["d_mx"], float(Df.max().item()))
        a["conv_ss"] += float((conv * conv).sum().item())
        a["lr_ss"] += float((lr * lr).sum().item())
        a["beta_abs"] += float(module.beta.abs().mean().item())
        a["conv_abs"] += float(conv.abs().sum().item())
        a["lr_abs"] += float(lr.abs().sum().item())
        a["lr_gt"] += int((lr.abs() > conv.abs()).sum().item())

        ch_sum = g.sum(dim=(0, 2)).double().cpu().numpy()
        ch_pos = (g > 0).sum(dim=(0, 2)).double().cpu().numpy()
        a["chan_sum"] = ch_sum if a["chan_sum"] is None else a["chan_sum"] + ch_sum
        a["chan_pos"] = ch_pos if a["chan_pos"] is None else a["chan_pos"] + ch_pos
        a["chan_n"] += B * T

        ps = g.mean(dim=(0, 1)).double().cpu().numpy()
        a["pos_sum"] = ps if a["pos_sum"] is None else a["pos_sum"] + ps
        a["pos_n"] += 1

        step = max(1, gf.numel() // 20000)
        a["g_samp"].append(gf[::step].cpu().numpy())
        a["d_samp"].append(Df[::step].cpu().numpy())
    return hook


for l, blk in enumerate(model.blocks):
    blk.ffn.act.register_forward_hook(make_hook(l))

with torch.no_grad():
    for xb in batches:
        model(xb.to(device))

print("GPU h_max:", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB" if device == "cuda" else "")


def q(a, ps):
    return np.percentile(a, ps)


print("\n=== g = D/(D^2+1) 逐层统计 (g 范围 [-0.5, 0.5]) ===")
print("L   mean     std    P(g>0)  |g|p50 |g|p99  |D|mean  frac|D|<1  convRMS  lrRMS   beta   mean|conv| mean|lr| P(|lr|>|conv|)   D_RMS")
for l in range(L):
    a = acc[l]
    gs = np.concatenate(a["g_samp"]).astype(np.float64)
    dsmp = np.concatenate(a["d_samp"]).astype(np.float64)
    mean = a["s"] / a["n"]
    std = (a["ss"] / a["n"] - mean ** 2) ** 0.5
    pos = a["pos"] / a["n"]
    d_mean = a["d_s"] / a["n"]
    d_rms = (a["d_ss"] / a["n"]) ** 0.5
    conv_rms = (a["conv_ss"] / a["n"]) ** 0.5
    lr_rms = (a["lr_ss"] / a["n"]) ** 0.5
    frac_small = float(np.mean(np.abs(dsmp) < 1.0))
    print("%02d %8.4f %7.4f %7.3f %7.4f %7.4f %7.4f %8.3f %7.4f %7.4f %8.3f %10.4f %8.4f %10.3f %8.4f"
          % (l, mean, std, pos, q(np.abs(gs), 50), q(np.abs(gs), 99),
             abs(d_mean), frac_small, conv_rms, lr_rms, a["beta_abs"] / 8,
             a["conv_abs"] / a["n"], a["lr_abs"] / a["n"], a["lr_gt"] / a["n"],
             d_rms))

print("\nrecon max abs diff:", max(acc[l].get("chk", 0.0) for l in range(L)))

print("\n=== 通道层面的门控一致性 ===")
print("L   chan_mean_abs  chan_pos_frac(mean)  frac_channels>90%同号  frac_channels>99%同号")
for l in range(L):
    a = acc[l]
    cm = a["chan_sum"] / a["chan_n"]
    cp = a["chan_pos"] / a["chan_n"]
    same90 = np.mean((cp > 0.9) | (cp < 0.1))
    same99 = np.mean((cp > 0.99) | (cp < 0.01))
    print("%02d %10.4f %14.3f %22.3f %22.3f"
          % (l, np.mean(np.abs(cm)), np.mean(cp), same90, same99))

print("\n=== 位置依赖（T=512，均值 abs g） ===")
print("L   pos0     pos1     mid      last")
for l in range(L):
    a = acc[l]
    pm = np.abs(a["pos_sum"] / a["pos_n"])
    print("%02d %8.4f %8.4f %8.4f %8.4f" % (l, pm[0], pm[1], pm[256], pm[-1]))
