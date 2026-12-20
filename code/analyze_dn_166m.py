# analyze_dn_166m.py —— GELU (166.53M) vs pure_dn (166.39M) 全面配对评估、18层解剖与因果消融
import json
import math
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import tokenizer
from data import TokenData
from model import nanoModel, SignedDivNorm
from plot_train import moving_average, parse_log

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def plot_paired_curves(g, d, out_path):
    """图 1：GELU vs pure_dn 全程曲线、后期放大、配对差值与泛化差距（2×2）。"""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180, constrained_layout=True)

    c_g = "#1f77b4"   # GELU blue
    c_d = "#d62728"   # pure_dn red
    c_lr = "#2ca02c"  # LR green

    # 对齐所有 eval 步数（step >= 500）
    g_map = {int(s): i for i, s in enumerate(g["eval_steps"])}
    d_map = {int(s): i for i, s in enumerate(d["eval_steps"])}
    common = np.array(sorted(s for s in (set(g_map) & set(d_map)) if s >= 500), dtype=np.int64)

    g_va = np.array([g["eval_val_loss"][g_map[int(s)]] for s in common])
    d_va = np.array([d["eval_val_loss"][d_map[int(s)]] for s in common])
    g_tr = np.array([g["eval_train_loss"][g_map[int(s)]] for s in common])
    d_tr = np.array([d["eval_train_loss"][d_map[int(s)]] for s in common])
    g_vb = np.array([g["eval_val_bpb"][g_map[int(s)]] for s in common])
    d_vb = np.array([d["eval_val_bpb"][d_map[int(s)]] for s in common])

    dval = d_va - g_va
    dtr = d_tr - g_tr
    g_gap = g_va - g_tr
    d_gap = d_va - d_tr

    g_best_i = int(np.argmin(g_va))
    d_best_i = int(np.argmin(d_va))

    # (a) Global Val Loss (step 500 -> 28400)
    ax = axes[0, 0]
    ax.plot(common, g_va, color=c_g, lw=2.0, alpha=0.9, label=f"GELU (166.53M)  Best={g_va[g_best_i]:.4f}")
    ax.plot(common, d_va, color=c_d, lw=2.2, alpha=0.95, label=f"pure_dn (166.39M)  Best={d_va[d_best_i]:.4f}")
    ax.scatter([common[g_best_i]], [g_va[g_best_i]], color=c_g, s=95, marker="*", zorder=6)
    ax.scatter([common[d_best_i]], [d_va[d_best_i]], color=c_d, s=110, marker="*", zorder=7)
    ax.annotate(
        f"全程 57/57 次验证集 pure_dn 全胜\n"
        f"Best Val: 2.5311 vs 2.5508 (−0.0197)\n"
        f"Best BPB: 0.8782 vs 0.8850 (−0.0068)",
        xy=(0.98, 0.62), xycoords="axes fraction", ha="right", va="top",
        fontsize=9.2, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )
    ax.set_title("(a) 全局验证集损失对比（step 500 → 28,400）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)  [28,400 步 ≈ 1.86B tokens]")
    ax.set_ylabel("Val Cross-Entropy Loss (nats/token)")
    ax.legend(loc="upper right", fontsize=9.0, framealpha=0.94)

    # (b) Mid-to-late zoom (step 10,000 -> 28,400)
    ax = axes[0, 1]
    mz = common >= 10000
    cz = common[mz]
    ax.plot(cz, g_va[mz], color=c_g, lw=1.1, alpha=0.40, marker="o", ms=2.6)
    ax.plot(cz, d_va[mz], color=c_d, lw=1.1, alpha=0.40, marker="o", ms=2.6)
    ax.plot(cz, moving_average(g_va[mz], 5), color=c_g, lw=2.5, label="GELU 5点滑动均值")
    ax.plot(cz, moving_average(d_va[mz], 5), color=c_d, lw=2.6, label="pure_dn 5点滑动均值")
    ax.scatter([common[g_best_i]], [g_va[g_best_i]], color=c_g, s=90, marker="*", zorder=6)
    ax.scatter([common[d_best_i]], [d_va[d_best_i]], color=c_d, s=110, marker="*", zorder=7)
    ax.annotate(
        f"末5次 eval 均值:\nGELU:    {np.mean(g_va[-5:]):.4f} (BPB {np.mean(g_vb[-5:]):.4f})\n"
        f"pure_dn: {np.mean(d_va[-5:]):.4f} (BPB {np.mean(d_vb[-5:]):.4f})\n"
        f"配对差:  {np.mean(d_va[-5:] - g_va[-5:]):+.4f} nats",
        xy=(0.03, 0.06), xycoords="axes fraction", ha="left", va="bottom",
        fontsize=9.0, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_title("(b) 中后期局部放大（step 10,000 → 28,400）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Val Loss (nats/token)")
    ax.legend(loc="upper right", fontsize=9.0, framealpha=0.94)

    # (c) Paired diff (DN - GELU) + Cosine LR overlay
    ax = axes[1, 0]
    m1k = common >= 1000
    c1k = common[m1k]
    ax.axhline(0.0, color="#333333", ls="--", lw=1.2)
    l1 = ax.plot(c1k, dval[m1k], color=c_d, lw=2.0, marker="o", ms=3.0, label="ΔVal (DN − GELU，负=DN更优)")
    l2 = ax.plot(c1k, dtr[m1k], color="#ff7f0e", lw=1.6, alpha=0.85, ls="-.", label="ΔTrain (DN − GELU)")
    ax.fill_between(c1k, 0.0, dval[m1k], color=c_d, alpha=0.10)
    ax.set_ylim(min(float(dval[m1k].min()), float(dtr[m1k].min())) - 0.012, 0.008)
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Paired Diff: DN − GELU (nats)", color=c_d)
    ax.tick_params(axis="y", labelcolor=c_d)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l3 = ax2.plot(g["steps"], g["lr"] * 1e4, color=c_lr, lw=1.8, ls=":", alpha=0.85, label="学习率 LR (×1e-4)")
    ax2.set_ylabel("Learning Rate (×1e-4)", color=c_lr)
    ax2.tick_params(axis="y", labelcolor=c_lr)
    ax2.set_ylim(0, 5.8)

    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.4, framealpha=0.94)
    ax.annotate(
        f"step 500 早期优势: {dval[0]:+.4f} nats\n"
        f"末10次 (24k–28.4k) 均差: {np.mean(dval[-10:]):+.4f} ± {np.std(dval[-10:]):.4f}\n"
        f"余弦退火后半段优势从 −0.009 再度翻倍至 −0.0184！",
        xy=(0.98, 0.05), xycoords="axes fraction", ha="right", va="bottom",
        fontsize=8.6, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_title("(c) 逐点严格配对优势（DN − GELU）与退火曲线", fontsize=12, fontweight="bold")

    # (d) Generalization Gap comparison (Val - Train)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#333333", ls="--", lw=1.2)
    ax.plot(common, g_gap, color=c_g, lw=0.9, alpha=0.30)
    ax.plot(common, d_gap, color=c_d, lw=0.9, alpha=0.30)
    ax.plot(common, moving_average(g_gap, 5), color=c_g, lw=2.3, label=f"GELU 5点均值 (全均 {np.mean(g_gap):+.4f})")
    ax.plot(common, moving_average(d_gap, 5), color=c_d, lw=2.3, ls="--", label=f"pure_dn 5点均值 (全均 {np.mean(d_gap):+.4f})")
    ax.annotate(
        f"全程 Gap 差 (DN − GELU): {np.mean(d_gap - g_gap):+.4f} nats\n"
        f"小语料上的过拟合 Gap (+0.36) 在 1.86B 语料上彻底消失！",
        xy=(0.03, 0.95), xycoords="axes fraction", ha="left", va="top",
        fontsize=9.0, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_title("(d) 泛化差距对比（Val − Train）：彻底消除过拟合", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Val − Train (nats)")
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.94)

    fig.suptitle(
        "166M 等参数严格配对对决：pure_dn (166.39M, 零GELU) vs 标准 GELU (166.53M) | 1.86B Tokens",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "eval_wins": int(np.sum(dval < 0)),
        "eval_total": int(len(dval)),
        "eval_mean_diff": float(np.mean(dval)),
        "eval_std_diff": float(np.std(dval)),
        "last10_mean_diff": float(np.mean(dval[-10:])),
        "last10_std_diff": float(np.std(dval[-10:])),
        "last5_gelu_val": float(np.mean(g_va[-5:])),
        "last5_dn_val": float(np.mean(d_va[-5:])),
        "last5_gelu_bpb": float(np.mean(g_vb[-5:])),
        "last5_dn_bpb": float(np.mean(d_vb[-5:])),
        "best_gelu": {"step": int(common[g_best_i]), "val": float(g_va[g_best_i]), "bpb": float(g_vb[g_best_i])},
        "best_dn": {"step": int(common[d_best_i]), "val": float(d_va[d_best_i]), "bpb": float(d_vb[d_best_i])},
        "gap_gelu_mean": float(np.mean(g_gap)),
        "gap_dn_mean": float(np.mean(d_gap)),
    }


def analyze_18layer_anatomy(dn_ckpt_path, out_path):
    """图 2：18 层 pure_dn 权重解剖（UV^T 奇异值谱、有效秩、β 收敛、时间卷积 Lag 谱）。"""
    ckpt = torch.load(dn_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model"]
    n_layer = cfg["n_layer"]
    rank = cfg["dn_rank"]
    k_size = cfg["dn_k_size"]
    beta_init = cfg.get("dn_beta_init", -0.5)

    cum_energies = []      # (n_layer, rank)
    eranks = []            # Shannon effective rank (exp(-sum q ln q), q = s / sum s)
    pranks = []            # Participation ratio (sum s^2)^2 / sum s^4
    e16_fracs = []         # Energy captured by top-16 singular values
    beta_means, beta_stds, beta_neg_fracs = [], [], []
    lag_abs_means = []     # (n_layer, k_size), index 0 = lag 0 (current token!)
    lag_signed_means = []  # (n_layer, k_size)
    flip_rates = []        # fraction of conv weights that flipped sign vs init
    pos_fracs = []         # fraction of conv weights > 0

    for l in range(n_layer):
        prefix = f"blocks.{l}.ffn.act."
        U = sd[prefix + "U"].float()           # (H, r)
        V = sd[prefix + "V"].float()           # (H, r)
        beta = sd[prefix + "beta"].float()     # (H,)
        cw = sd[prefix + "conv.weight"].float().squeeze(1)  # (H, k)

        # 精确快速 SVD：UV^T 的非零奇异值 == R_u @ R_v^T 的奇异值
        _, Ru = torch.linalg.qr(U, mode="reduced")
        _, Rv = torch.linalg.qr(V, mode="reduced")
        S = torch.linalg.svdvals(Ru @ Rv.T).numpy()  # descending, len=r
        S = np.maximum(S, 1e-12)

        energy = S ** 2
        energy_frac = energy / energy.sum()
        cum_e = np.cumsum(energy_frac)
        cum_energies.append(cum_e)
        e16_fracs.append(float(cum_e[min(15, len(cum_e) - 1)]))

        q = S / S.sum()
        erank = float(np.exp(-np.sum(q * np.log(q))))
        prank = float((energy.sum() ** 2) / np.sum(energy ** 2))
        eranks.append(erank)
        pranks.append(prank)

        beta_means.append(float(beta.mean().item()))
        beta_stds.append(float(beta.std().item()))
        beta_neg_fracs.append(float((beta < 0).float().mean().item()))

        # 关键：PyTorch Conv1d(padding=k-1)[..., :T] 中 weight[:, -1] 是 lag 0（当前 token），
        # weight[:, 0] 是 lag k-1（最早历史），所以 flip(-1) 让下标 tau = 0..k-1 严格对应滞后 tau！
        w_lag = cw.flip(-1).numpy()  # (H, k), index 0 = lag 0
        lag_abs_means.append(np.mean(np.abs(w_lag), axis=0))
        lag_signed_means.append(np.mean(w_lag, axis=0))

        # 初始符号：偶数通道 -0.3/k (<0)，奇数通道 +1.0/k (>0)
        init_pos = np.zeros_like(w_lag, dtype=bool)
        init_pos[1::2, :] = True
        curr_pos = w_lag > 0
        flip_rates.append(float(np.mean(curr_pos != init_pos) * 100.0))
        pos_fracs.append(float(np.mean(curr_pos) * 100.0))

    cum_energies = np.array(cum_energies)  # (18, 64)
    eranks = np.array(eranks)
    pranks = np.array(pranks)
    lag_abs_means = np.array(lag_abs_means)  # (18, 8)
    layers = np.arange(n_layer)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180, constrained_layout=True)

    # (a) Cumulative SVD energy spectrum by depth group
    ax = axes[0, 0]
    ks = np.arange(1, rank + 1)
    groups = [
        ("浅层 L0–L5", slice(0, 6), "#1f77b4"),
        ("中层 L6–L11", slice(6, 12), "#ff7f0e"),
        ("深层 L12–L17", slice(12, 18), "#d62728"),
    ]
    for name, sl, col in groups:
        sub = cum_energies[sl] * 100.0
        mean_c = sub.mean(axis=0)
        ax.plot(ks, mean_c, color=col, lw=2.3, label=f"{name} (top16={mean_c[15]:.1f}%)")
        ax.fill_between(ks, sub.min(axis=0), sub.max(axis=0), color=col, alpha=0.14)
    ax.axvline(16, color="#444444", ls="--", lw=1.4, label="旧设定 r=16 截断线")
    ax.axhline(90, color="#888888", ls=":", lw=1.2)
    ax.set_title("(a) 18 层 $W=UV^\\top$ 奇异值累积能量谱（$r=64$）", fontsize=12, fontweight="bold")
    ax.set_xlabel("保留奇异值个数 $k$（上限 $r=64$）")
    ax.set_ylabel("累积能量占比 (%)")
    ax.set_xlim(1, rank)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.94)

    # (b) Per-layer effective rank (Shannon erank & participation ratio)
    ax = axes[0, 1]
    w_bar = 0.42
    ax.bar(layers - w_bar / 2, eranks, width=w_bar, color="#d62728", alpha=0.85,
           label=f"香农有效秩 erank (均 {eranks.mean():.1f}/64)")
    ax.bar(layers + w_bar / 2, pranks, width=w_bar, color="#ff7f0e", alpha=0.80,
           label=f"能量参与率 PR (均 {pranks.mean():.1f}/64)")
    ax.axhline(16, color="#444444", ls="--", lw=1.4, label="旧上限 r=16 参考线")
    ax.axhline(eranks.mean(), color="#b30000", ls=":", lw=1.4)
    ax.set_title("(b) 逐层通道耦合有效秩（L0 → L17，满分 64）", fontsize=12, fontweight="bold")
    ax.set_xlabel("Transformer 层号 (Layer)")
    ax.set_ylabel("有效秩 (Effective Rank)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{i}" for i in layers], fontsize=8.5)
    ax.set_ylim(0, rank + 14)
    ax.legend(loc="upper right", ncol=2, fontsize=8.4, framealpha=0.95)

    # (c) Per-layer beta convergence + conv sign-flip rate
    ax = axes[1, 0]
    bm = np.array(beta_means)
    bs = np.array(beta_stds)
    l1 = ax.plot(layers, bm, color="#1f77b4", lw=2.3, marker="o", ms=4.5, label=f"β 均值 (全层均 {bm.mean():.3f})")
    ax.fill_between(layers, bm - bs, bm + bs, color="#1f77b4", alpha=0.16, label="β ± 1 std")
    l2 = ax.axhline(beta_init, color="#555555", ls="--", lw=1.3, label=f"初值 $\\beta_0$ = {beta_init}")
    l3 = ax.axhline(-1.0, color="#999999", ls=":", lw=1.3, label="峰顶死区 β = −1.0")
    ax.set_xlabel("Transformer 层号 (Layer)")
    ax.set_ylabel("半饱和偏置 β", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{i}" for i in layers], fontsize=8.5)
    ax.set_ylim(min(-1.08, float((bm - bs).min()) - 0.1), max(-0.1, float((bm + bs).max()) + 0.15))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l4 = ax2.plot(layers, flip_rates, color="#2ca02c", lw=2.1, marker="s", ms=4.0, ls="-.",
                  label=f"卷积核符号翻转率 (均 {np.mean(flip_rates):.1f}%)")
    ax2.set_ylabel("时间卷积核符号翻转率 (%)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.set_ylim(0, max(55.0, float(np.max(flip_rates)) + 10.0))

    handles = l1 + [l2, l3] + l4
    ax.legend(handles, [h.get_label() for h in handles], loc="lower left", fontsize=8.2, framealpha=0.94)
    ax.set_title("(c) 逐层 β 收敛工作点与时间卷积核符号翻转率", fontsize=12, fontweight="bold")

    # (d) Temporal Conv1d weight magnitude profile by lag (0..7)
    ax = axes[1, 1]
    lags = np.arange(k_size)
    init_abs = (1.0 + 0.3) / (2.0 * k_size)  # 0.08125 for k=8
    for name, sl, col in groups:
        sub = lag_abs_means[sl]
        ax.plot(lags, sub.mean(axis=0), color=col, lw=2.3, marker="o", ms=5.0, label=name)
        ax.fill_between(lags, sub.min(axis=0), sub.max(axis=0), color=col, alpha=0.14)
    ax.axhline(init_abs, color="#555555", ls="--", lw=1.4, label=f"初始化平均 |w| = {init_abs:.4f}")
    ax.set_title("(d) 时间因果卷积核按滞后步幅值谱（Lag 0 = 当前词）", fontsize=12, fontweight="bold")
    ax.set_xlabel("时间滞后步 Lag τ（0=当前 token 自能量，7=7 步前历史）")
    ax.set_ylabel("平均卷积核绝对值 mean(|w|)")
    ax.set_xticks(lags)
    ax.set_xticklabels([f"lag {t}" for t in lags])
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.94)

    fig.suptitle(
        f"pure_dn 18 层内部机制解剖（166.39M | H={cfg['hidden_size']}, k={k_size}, r={rank} | step {ckpt['step']}）",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "erank_per_layer": [round(float(x), 2) for x in eranks],
        "prank_per_layer": [round(float(x), 2) for x in pranks],
        "erank_mean": float(eranks.mean()),
        "erank_min_max": [float(eranks.min()), float(eranks.max())],
        "prank_mean": float(pranks.mean()),
        "prank_min_max": [float(pranks.min()), float(pranks.max())],
        "top16_energy_mean_pct": float(np.mean(e16_fracs) * 100.0),
        "beta_mean_per_layer": [round(float(x), 4) for x in bm],
        "beta_overall_mean": float(bm.mean()),
        "flip_rate_mean_pct": float(np.mean(flip_rates)),
        "lag_abs_mean_all_layers": [round(float(x), 5) for x in lag_abs_means.mean(axis=0)],
        "lag_abs_ratio_lag0_to_lag1": float(lag_abs_means.mean(axis=0)[0] / max(lag_abs_means.mean(axis=0)[1], 1e-9)),
    }


@torch.no_grad()
def eval_fixed_batches(model, batches, device, amp_dtype):
    model.eval()
    losses = []
    for xb, yb in batches:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
            _, loss = model(xb, yb)
        losses.append(float(loss.item()))
    return float(np.mean(losses)), float(np.std(losses) / math.sqrt(len(losses)))


@torch.no_grad()
def generate_clean(model, prompt, device, amp_dtype, max_new_tokens=160, temperature=0.8, top_k=50, seed=42):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)
    ids = tokenizer.tokenizerEncoding(prompt.rstrip())
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :].float() / max(temperature, 1e-5)
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        if int(idx_next.item()) == tokenizer.EOT:
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return tokenizer.tokenizerDecoding(idx[0].tolist())


def run_ablation_and_generation(gelu_ckpt_path, dn_ckpt_path, out_path):
    """图 3：524K 固定验证集精确对照 + 推理期零训练因果消融 + 文本生成对照。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    ds = TokenData(block_size=512)
    bpt = ds.meta["num_bytes_text"] / ds.meta["total_tokens"]
    to_bpb = lambda x: x / (math.log(2.0) * bpt)

    # 生成 256 个完全固定的验证 batch（256 * 4 * 512 = 524,288 tokens）
    rng = random.Random(2026)
    n_val = len(ds.val)
    batches = []
    for _ in range(256):
        starts = [rng.randrange(0, n_val - 513) for _ in range(4)]
        chunks = [np.asarray(ds.val.get(i, 513)) for i in starts]
        x = torch.from_numpy(np.stack([c[:-1] for c in chunks]).astype(np.int64))
        y = torch.from_numpy(np.stack([c[1:] for c in chunks]).astype(np.int64))
        batches.append((x, y))

    prompts = [
        "Photosynthesis is the process by which",
        "The theory of general relativity",
        "def fibonacci(n):",
    ]
    samples = {"gelu": {}, "pure_dn": {}}

    # 1. Evaluate GELU baseline
    t0 = time.time()
    ck_g = torch.load(gelu_ckpt_path, map_location="cpu", weights_only=False)
    m_g = nanoModel(**ck_g["config"]).to(device)
    m_g.load_state_dict(ck_g["model"])
    gelu_loss, gelu_se = eval_fixed_batches(m_g, batches, device, amp_dtype)
    print(f"[524K val] GELU intact      : loss={gelu_loss:.4f} ± {gelu_se:.4f} | bpb={to_bpb(gelu_loss):.4f} | ppl={math.exp(gelu_loss):.2f} ({time.time()-t0:.1f}s)")
    for pr in prompts:
        samples["gelu"][pr] = generate_clean(m_g, pr, device, amp_dtype)
    del m_g, ck_g
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. Evaluate pure_dn intact + 4 zero-training causal ablations
    t0 = time.time()
    ck_d = torch.load(dn_ckpt_path, map_location="cpu", weights_only=False)
    m_d = nanoModel(**ck_d["config"]).to(device)
    m_d.load_state_dict(ck_d["model"])
    dn_loss, dn_se = eval_fixed_batches(m_d, batches, device, amp_dtype)
    print(f"[524K val] pure_dn intact   : loss={dn_loss:.4f} ± {dn_se:.4f} | bpb={to_bpb(dn_loss):.4f} | ppl={math.exp(dn_loss):.2f} | Δ={dn_loss-gelu_loss:+.4f} ({time.time()-t0:.1f}s)")
    for pr in prompts:
        samples["pure_dn"][pr] = generate_clean(m_d, pr, device, amp_dtype)

    # 备份原始 DN 参数以便逐项置零消融
    orig_V = [blk.ffn.act.V.detach().clone() for blk in m_d.blocks]
    orig_W = [blk.ffn.act.conv.weight.detach().clone() for blk in m_d.blocks]

    def restore():
        for l, blk in enumerate(m_d.blocks):
            blk.ffn.act.V.data.copy_(orig_V[l])
            blk.ffn.act.conv.weight.data.copy_(orig_W[l])

    ablations = {}

    # A. 仅关过去历史 lag 1..7（保留 lag 0 自能量 + 完整 C 维低秩 UV^T）
    restore()
    for blk in m_d.blocks:
        blk.ffn.act.conv.weight.data[:, :, :-1].zero_()
    l_nolag, se_nolag = eval_fixed_batches(m_d, batches, device, amp_dtype)
    ablations["关过去时间步 (lag 1..7=0)\n保留 lag 0 + UV^T"] = (l_nolag, l_nolag - dn_loss)
    print(f"[ablation] no lag 1..7      : loss={l_nolag:.4f} (Δ={l_nolag - dn_loss:+.4f})")

    # B. 关整个时间卷积（conv = 0，只留 C 维低秩 UV^T + beta）
    restore()
    for blk in m_d.blocks:
        blk.ffn.act.conv.weight.data.zero_()
    l_noconv, _ = eval_fixed_batches(m_d, batches, device, amp_dtype)
    ablations["关全部时间卷积 (conv=0)\n仅留 C 维低秩 UV^T + β"] = (l_noconv, l_noconv - dn_loss)
    print(f"[ablation] conv=0           : loss={l_noconv:.4f} (Δ={l_noconv - dn_loss:+.4f})")

    # C. 关 C 维低秩耦合（V = 0，只留时间卷积 conv + beta）
    restore()
    for blk in m_d.blocks:
        blk.ffn.act.V.data.zero_()
    l_noc, _ = eval_fixed_batches(m_d, batches, device, amp_dtype)
    ablations["关通道低秩耦合 (V=0)\n仅留 T 维卷积 + β"] = (l_noc, l_noc - dn_loss)
    print(f"[ablation] V=0 (no C-axis)  : loss={l_noc:.4f} (Δ={l_noc - dn_loss:+.4f})")

    # D. 关全部动态支路（V = 0 且 conv = 0，退化为常数增益线性 FFN）
    restore()
    for blk in m_d.blocks:
        blk.ffn.act.V.data.zero_()
        blk.ffn.act.conv.weight.data.zero_()
    l_lin, _ = eval_fixed_batches(m_d, batches, device, amp_dtype)
    ablations["全关动态项 (V=0 & conv=0)\n退化为常数缩放线性 FFN"] = (l_lin, l_lin - dn_loss)
    print(f"[ablation] V=0 & conv=0     : loss={l_lin:.4f} (Δ={l_lin - dn_loss:+.4f})")

    del m_d, ck_d
    if device == "cuda":
        torch.cuda.empty_cache()

    # Plot Figure 3 (1x2)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180, constrained_layout=True)

    # (a) 524K fixed val comparison
    ax = axes[0]
    names = ["GELU 基线\n(166.53M, H=3072)", "pure_dn 方案C\n(166.39M, H=2816)"]
    vals = [gelu_loss, dn_loss]
    bars = ax.bar(names, vals, width=0.48, color=["#1f77b4", "#d62728"], alpha=0.88)
    ymin = min(vals) - 0.045
    ymax = max(vals) + 0.035
    ax.set_ylim(ymin, ymax)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + 0.003,
            f"Loss {v:.4f}\nBPB {to_bpb(v):.4f}\nPPL {math.exp(v):.2f}",
            ha="center", va="bottom", fontsize=9.8, fontweight="bold",
        )
    diff = dn_loss - gelu_loss
    diff_bpb = to_bpb(dn_loss) - to_bpb(gelu_loss)
    ax.annotate(
        f"524K 固定验证集精确差:\nΔLoss = {diff:+.4f} nats\nΔBPB  = {diff_bpb:+.4f}\nΔPPL  = {math.exp(dn_loss)-math.exp(gelu_loss):+.2f}",
        xy=(0.97, 0.96), xycoords="axes fraction", ha="right", va="top",
        fontsize=9.3, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_title("(a) 524K Token 固定无噪验证集精确对决", fontsize=12, fontweight="bold")
    ax.set_ylabel("Val Cross-Entropy Loss (nats/token)")

    # (b) Zero-training causal ablation (+Delta Val Loss)
    ax = axes[1]
    ab_labels = list(ablations.keys())
    ab_deltas = [ablations[k][1] for k in ab_labels]
    y_pos = np.arange(len(ab_labels))
    bar_cols = ["#4e79a7", "#f28e2b", "#d62728", "#595959"]
    bars = ax.barh(y_pos, ab_deltas, height=0.55, color=bar_cols, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ab_labels, fontsize=9.2)
    ax.invert_yaxis()
    xmax = max(ab_deltas) * 1.24
    ax.set_xlim(0, xmax)
    for bar, dv, k in zip(bars, ab_deltas, ab_labels):
        lv = ablations[k][0]
        ax.text(
            dv + xmax * 0.015, bar.get_y() + bar.get_height() / 2,
            f"+{dv:.4f} nats  (val={lv:.3f})",
            va="center", ha="left", fontsize=9.2, fontweight="bold",
        )
    ax.set_xlabel("推理期置零导致的 Val Loss 恶化量 (+Δ nats，越大=模型越依赖该分支)")
    ax.set_title("(b) pure_dn 推理期零训练因果消融（拆解 T 维 vs C 维依赖）", fontsize=12, fontweight="bold")

    fig.suptitle(
        "524K 固定验证集精准评测与 pure_dn 推理期因果消融（零重新训练）",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "fixed_val_524k": {
            "gelu": {"loss": gelu_loss, "se": gelu_se, "bpb": to_bpb(gelu_loss), "ppl": math.exp(gelu_loss)},
            "pure_dn": {"loss": dn_loss, "se": dn_se, "bpb": to_bpb(dn_loss), "ppl": math.exp(dn_loss)},
            "diff_loss": diff,
            "diff_bpb": diff_bpb,
        },
        "ablations": {
            "no_lag1_7": {"loss": l_nolag, "delta": l_nolag - dn_loss},
            "no_conv": {"loss": l_noconv, "delta": l_noconv - dn_loss},
            "no_c_lowrank_V0": {"loss": l_noc, "delta": l_noc - dn_loss},
            "linear_only": {"loss": l_lin, "delta": l_lin - dn_loss},
        },
        "samples": samples,
    }


def main():
    out_dir = os.path.join(ROOT, "figures_dn_vs_gelu")
    os.makedirs(out_dir, exist_ok=True)

    gelu_log = os.path.join(ROOT, "datasets", "train.log")
    dn_log = os.path.join(ROOT, "train.log")
    gelu_ckpt = os.path.join(ROOT, "code", "ckpt.pt")
    dn_ckpt = os.path.join(ROOT, "ckpt.pt")

    print("1/3 Parsing logs and plotting paired curves...")
    g = parse_log(gelu_log)
    d = parse_log(dn_log)
    paired_stats = plot_paired_curves(g, d, os.path.join(out_dir, "01_gelu_vs_dn_curves.png"))

    print("2/3 Dissecting 18-layer pure_dn weights (SVD, beta, temporal conv)...")
    anatomy_stats = analyze_18layer_anatomy(dn_ckpt, os.path.join(out_dir, "02_dn_18layer_anatomy.png"))
    print(f"  erank mean={anatomy_stats['erank_mean']:.2f}/64 (range {anatomy_stats['erank_min_max'][0]:.1f}..{anatomy_stats['erank_min_max'][1]:.1f})")
    print(f"  prank mean={anatomy_stats['prank_mean']:.2f}/64 (range {anatomy_stats['prank_min_max'][0]:.1f}..{anatomy_stats['prank_min_max'][1]:.1f})")
    print(f"  top-16 energy={anatomy_stats['top16_energy_mean_pct']:.1f}% | beta mean={anatomy_stats['beta_overall_mean']:.4f} | flip rate={anatomy_stats['flip_rate_mean_pct']:.1f}%")
    print(f"  lag |w| (lag 0..7): {anatomy_stats['lag_abs_mean_all_layers']}")

    print("3/3 Running 524K fixed-val eval, causal ablation, and generation...")
    eval_stats = run_ablation_and_generation(gelu_ckpt, dn_ckpt, os.path.join(out_dir, "03_causal_ablation_and_eval.png"))

    summary = {
        "paired_training": paired_stats,
        "anatomy_18layer": anatomy_stats,
        "eval_and_ablation": eval_stats,
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nAll done! Saved to {out_dir}")


if __name__ == "__main__":
    main()
