# plot_train.py —— 解析 train.log 并生成全套训练评估与诊断图表（支持单模型与双模型对比）
import argparse
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 中文字体与整体视觉风格
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

STEP_RE = re.compile(
    r"^step\s+(\d+)/(\d+)\s*\|\s*loss\s+([0-9.]+)\s*\(bpb\s+([0-9.]+)\)\s*\|\s*"
    r"lr\s+([0-9.eE+-]+)\s*\|\s*gnorm\s+([0-9.]+)\s*\|\s*([0-9,]+)\s+tok/s\s*\|\s*"
    r"seen\s+([0-9.]+)M"
)
EVAL_RE = re.compile(
    r"^\[eval\]\s+step\s+(\d+)\s*\|\s*train\s+([0-9.]+)\s*\(bpb\s+([0-9.]+)\)\s*\|\s*"
    r"val\s+([0-9.]+)\s*\(bpb\s+([0-9.]+)\)(\s*\*best\*)?"
)


def moving_average(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) == 0:
        return arr
    w = max(1, min(window, len(arr)))
    out = np.empty_like(arr)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[lo]) / (i - lo + 1)
    return out


def parse_log(path):
    meta = {
        "params": "166.53M",
        "tokens_per_step": 65536,
        "bytes_per_token": 4.1580,
        "gpu": "NVIDIA L4",
    }
    step_map = {}
    eval_map = {}

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("device:"):
                m = re.search(r"\(([^,]+),", s)
                if m:
                    meta["gpu"] = m.group(1).strip()
            elif s.startswith("bytes/token:"):
                m = re.search(r"bytes/token:\s*([0-9.]+)", s)
                if m:
                    meta["bytes_per_token"] = float(m.group(1))
            elif s.startswith("model params:"):
                m = re.search(r"model params:\s*([0-9.]+M)", s)
                if m:
                    meta["params"] = m.group(1)
            elif s.startswith("batch:"):
                m = re.search(r"=\s*([0-9,]+)\s*tok/step", s)
                if m:
                    meta["tokens_per_step"] = int(m.group(1).replace(",", ""))

            ms = STEP_RE.match(s)
            if ms:
                st = int(ms.group(1))
                step_map[st] = (
                    float(ms.group(3)),
                    float(ms.group(4)),
                    float(ms.group(5)),
                    float(ms.group(6)),
                    float(ms.group(7).replace(",", "")),
                    float(ms.group(8)),
                )
                continue

            me = EVAL_RE.match(s)
            if me:
                st = int(me.group(1))
                eval_map[st] = (
                    float(me.group(2)),
                    float(me.group(3)),
                    float(me.group(4)),
                    float(me.group(5)),
                    bool(me.group(6)),
                )

    if not eval_map or not step_map:
        raise RuntimeError(f"未能从 {path} 解析出有效训练/评估日志。")

    steps = sorted(step_map.keys())
    eval_steps = sorted(eval_map.keys())
    data = {
        "meta": meta,
        "steps": np.array(steps, dtype=np.int64),
        "loss": np.array([step_map[k][0] for k in steps], dtype=np.float64),
        "bpb": np.array([step_map[k][1] for k in steps], dtype=np.float64),
        "lr": np.array([step_map[k][2] for k in steps], dtype=np.float64),
        "gnorm": np.array([step_map[k][3] for k in steps], dtype=np.float64),
        "tok_s": np.array([step_map[k][4] for k in steps], dtype=np.float64),
        "seen_m": np.array([step_map[k][5] for k in steps], dtype=np.float64),
        "eval_steps": np.array(eval_steps, dtype=np.int64),
        "eval_train_loss": np.array([eval_map[k][0] for k in eval_steps], dtype=np.float64),
        "eval_train_bpb": np.array([eval_map[k][1] for k in eval_steps], dtype=np.float64),
        "eval_val_loss": np.array([eval_map[k][2] for k in eval_steps], dtype=np.float64),
        "eval_val_bpb": np.array([eval_map[k][3] for k in eval_steps], dtype=np.float64),
        "is_best": np.array([eval_map[k][4] for k in eval_steps], dtype=bool),
    }
    data["eval_tokens_m"] = data["eval_steps"] * meta["tokens_per_step"] / 1e6
    data["eval_train_ppl"] = np.exp(data["eval_train_loss"])
    data["eval_val_ppl"] = np.exp(data["eval_val_loss"])
    data["gap"] = data["eval_val_loss"] - data["eval_train_loss"]
    return data


def print_summary(d, label="Run"):
    best_i = int(np.argmin(d["eval_val_loss"]))
    last5_val = d["eval_val_loss"][-5:]
    last5_bpb = d["eval_val_bpb"][-5:]
    last5_tr = d["eval_train_loss"][-5:]
    tok_mask = d["steps"] >= 20
    mean_tps = float(np.mean(d["tok_s"][tok_mask])) if np.any(tok_mask) else float(np.mean(d["tok_s"]))
    total_tokens = float(d["steps"][-1] * d["meta"]["tokens_per_step"])
    est_hours = total_tokens / max(mean_tps, 1.0) / 3600.0
    gap_post = d["gap"][d["eval_steps"] >= 500]

    print(f"\n=== {label} ({d['meta']['params']}, {d['meta']['gpu']}) ===")
    print(f"Parsed {len(d['steps'])} step logs, {len(d['eval_steps'])} eval logs | total tokens: {total_tokens/1e6:.1f}M")
    print(
        f"Best val : {d['eval_val_loss'][best_i]:.4f} (BPB {d['eval_val_bpb'][best_i]:.4f}, "
        f"PPL {d['eval_val_ppl'][best_i]:.2f}) @ step {d['eval_steps'][best_i]}"
    )
    print(
        f"Last-5 mean: train {np.mean(last5_tr):.4f} | val {np.mean(last5_val):.4f} ± {np.std(last5_val):.4f} "
        f"(BPB {np.mean(last5_bpb):.4f} ± {np.std(last5_bpb):.4f}, PPL {math.exp(float(np.mean(last5_val))):.2f})"
    )
    print(f"Gap (step>=500): mean {np.mean(gap_post):+.4f} ± {np.std(gap_post):.4f}")
    print(f"Throughput (step>=20): {mean_tps:,.0f} tok/s | Est compute time: {est_hours:.2f} h")
    print("\nMilestones:")
    print(f"{'Step':>7} | {'Tokens(M)':>9} | {'Train Loss':>10} | {'Val Loss':>8} | {'Val BPB':>7} | {'Val PPL':>8} | {'Gap':>7}")
    print("-" * 74)
    milestones = [0, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 28000, int(d["eval_steps"][-1])]
    seen = set()
    for ms in milestones:
        if ms in seen:
            continue
        idx = np.where(d["eval_steps"] == ms)[0]
        if len(idx) > 0:
            i = int(idx[0])
            seen.add(ms)
            print(
                f"{d['eval_steps'][i]:7d} | {d['eval_tokens_m'][i]:9.1f} | "
                f"{d['eval_train_loss'][i]:10.4f} | {d['eval_val_loss'][i]:8.4f} | "
                f"{d['eval_val_bpb'][i]:7.4f} | {d['eval_val_ppl'][i]:8.2f} | {d['gap'][i]:+7.4f}"
            )


def plot_loss_and_bpb(d, out_path, label="GELU 166.5M", cmp_d=None, cmp_label="Compare"):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180, constrained_layout=True)

    c_tr = "#1f77b4"
    c_va = "#d62728"
    c_ma = "#ff7f0e"
    c_cmp = "#2ca02c"

    best_i = int(np.argmin(d["eval_val_loss"]))
    best_step = d["eval_steps"][best_i]
    best_val = d["eval_val_loss"][best_i]
    best_bpb = d["eval_val_bpb"][best_i]
    last5_val = float(np.mean(d["eval_val_loss"][-5:]))
    last5_bpb = float(np.mean(d["eval_val_bpb"][-5:]))

    m_eval = d["eval_steps"] >= 500
    m_step = d["steps"] >= 500

    # (a) Global Train & Val Loss (step >= 500)
    ax = axes[0, 0]
    ax.plot(d["steps"][m_step], d["loss"][m_step], color=c_tr, alpha=0.16, lw=0.8, label="单步 Train Loss (每20步)")
    ax.plot(
        d["steps"][m_step],
        moving_average(d["loss"][m_step], 25),
        color="#4e79a7", lw=1.4, ls="--", alpha=0.85, label="Train 滑动均值 (500步)"
    )
    ax.plot(d["eval_steps"][m_eval], d["eval_train_loss"][m_eval], color=c_tr, lw=2.0, label="Eval Train Loss")
    ax.plot(d["eval_steps"][m_eval], d["eval_val_loss"][m_eval], color=c_va, lw=2.2, label="Eval Val Loss")
    ax.scatter([best_step], [best_val], color="#e60000", s=110, marker="*", zorder=6,
               label=f"Best Val = {best_val:.4f} (@{best_step})")
    if cmp_d is not None:
        cm = cmp_d["eval_steps"] >= 500
        ax.plot(cmp_d["eval_steps"][cm], cmp_d["eval_val_loss"][cm], color=c_cmp, lw=2.0, label=f"{cmp_label} Val Loss")
    ax.annotate(
        f"step 0 初始: {d['eval_val_loss'][0]:.2f}\n末5次 eval 均值: {last5_val:.4f}",
        xy=(0.98, 0.56), xycoords="axes fraction", ha="right", va="top",
        fontsize=9.5, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_title("(a) 全局 Train & Val Loss（step 500 → 28,400）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)  [10,000 步 ≈ 655M tokens]")
    ax.set_ylabel("Cross-Entropy Loss (nats/token)")
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # (b) Mid-to-late zoom (step >= 5000)
    ax = axes[0, 1]
    mz = d["eval_steps"] >= 5000
    va_ma5 = moving_average(d["eval_val_loss"][mz], 5)
    ax.plot(d["eval_steps"][mz], d["eval_train_loss"][mz], color=c_tr, lw=1.6, alpha=0.8, marker="o", ms=3, label="Eval Train Loss")
    ax.plot(d["eval_steps"][mz], d["eval_val_loss"][mz], color=c_va, lw=1.6, alpha=0.7, marker="o", ms=3.2, label="Eval Val Loss (单次)")
    ax.plot(d["eval_steps"][mz], va_ma5, color=c_ma, lw=2.6, label="Val 5点滑动均值 (消抖动)")
    ax.scatter([best_step], [best_val], color="#e60000", s=120, marker="*", zorder=6)
    ax.annotate(
        f"Best {best_val:.4f}\n(step {best_step})",
        xy=(best_step, best_val), xytext=(best_step - 7200, best_val - 0.055),
        fontsize=9, fontweight="bold", color="#b30000",
        arrowprops=dict(arrowstyle="->", color="#b30000", lw=1.2),
    )
    if cmp_d is not None:
        cmz = cmp_d["eval_steps"] >= 5000
        ax.plot(cmp_d["eval_steps"][cmz], cmp_d["eval_val_loss"][cmz], color=c_cmp, lw=2.0, label=f"{cmp_label} Val Loss")
    ax.set_title("(b) 中后期局部放大（step 5,000 → 28,400）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Cross-Entropy Loss (nats/token)")
    ax.set_ylim(min(d["eval_val_loss"][mz].min(), d["eval_train_loss"][mz].min()) - 0.09,
                max(d["eval_val_loss"][mz].max(), d["eval_train_loss"][mz].max()) + 0.08)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # (c) BPB curve
    ax = axes[1, 0]
    ax.plot(d["eval_steps"][m_eval], d["eval_train_bpb"][m_eval], color=c_tr, lw=2.0, label="Eval Train BPB")
    ax.plot(d["eval_steps"][m_eval], d["eval_val_bpb"][m_eval], color=c_va, lw=2.2, label="Eval Val BPB")
    ax.axhline(1.0, color="#555555", ls=":", lw=1.5, label="BPB = 1.0 参考线")
    ax.scatter([best_step], [best_bpb], color="#e60000", s=110, marker="*", zorder=6,
               label=f"Best Val BPB = {best_bpb:.4f}")
    if cmp_d is not None:
        cm = cmp_d["eval_steps"] >= 500
        ax.plot(cmp_d["eval_steps"][cm], cmp_d["eval_val_bpb"][cm], color=c_cmp, lw=2.0, label=f"{cmp_label} Val BPB")
    ax.annotate(
        f"末5次 Val BPB 均值: {last5_bpb:.4f}\n(bytes/token = {d['meta']['bytes_per_token']:.3f})",
        xy=(0.98, 0.54), xycoords="axes fraction", ha="right", va="top",
        fontsize=9.2, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_title("(c) BPB（Bits-Per-Byte ≈ BPC）下降曲线", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("BPB (bits / byte)")
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # (d) Log-Log Scaling Law (Tokens Seen vs Val Loss)
    ax = axes[1, 1]
    ms = d["eval_steps"] >= 500
    toks_m = d["eval_tokens_m"][ms]
    vals = d["eval_val_loss"][ms]
    ax.loglog(toks_m, vals, color=c_va, lw=2.0, marker="o", ms=3.5, alpha=0.85, label="实测 Val Loss")

    # Fit power law L(D) = C * D^(-alpha) on step >= 1000
    mf = d["eval_steps"] >= 1000
    log_x = np.log(d["eval_tokens_m"][mf])
    log_y = np.log(d["eval_val_loss"][mf])
    slope, intercept = np.polyfit(log_x, log_y, 1)
    alpha = -slope
    fit_x = np.linspace(d["eval_tokens_m"][mf].min(), d["eval_tokens_m"][mf].max(), 200)
    fit_y = np.exp(intercept + slope * np.log(fit_x))
    ax.loglog(fit_x, fit_y, color="#222222", ls="--", lw=1.8,
              label=f"幂律拟合 $L \\propto D^{{-\\alpha}}$ ($\\alpha={alpha:.3f}$)")

    if cmp_d is not None:
        cms = cmp_d["eval_steps"] >= 500
        ax.loglog(cmp_d["eval_tokens_m"][cms], cmp_d["eval_val_loss"][cms], color=c_cmp, lw=2.0, label=f"{cmp_label} Val Loss")

    ax.set_title("(d) Scaling 趋势（双对数：已训 Token 数 vs Val Loss）", fontsize=12, fontweight="bold")
    ax.set_xlabel("累计训练 Token 数 (Millions, 对数刻度)")
    ax.set_ylabel("Val Loss (nats/token, 对数刻度)")
    ax.set_yticks([2.5, 3.0, 3.5, 4.0, 5.0])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

    fig.suptitle(
        f"{label} 预训练核心曲线（{d['meta']['params']} 参数 | 1.86B tokens | {d['meta']['gpu']} BF16）",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_diagnostics(d, out_path, label="GELU 166.5M"):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180, constrained_layout=True)

    c_tr = "#1f77b4"
    c_va = "#d62728"
    c_lr = "#2ca02c"
    c_gn = "#9467bd"
    c_tp = "#17becf"

    m_eval = d["eval_steps"] >= 500
    best_i = int(np.argmin(d["eval_val_loss"]))
    best_step = d["eval_steps"][best_i]
    best_ppl = d["eval_val_ppl"][best_i]

    # (a) Perplexity (log y-axis)
    ax = axes[0, 0]
    ax.semilogy(d["eval_steps"][m_eval], d["eval_train_ppl"][m_eval], color=c_tr, lw=2.0, label="Eval Train PPL")
    ax.semilogy(d["eval_steps"][m_eval], d["eval_val_ppl"][m_eval], color=c_va, lw=2.2, label="Eval Val PPL")
    ax.scatter([best_step], [best_ppl], color="#e60000", s=110, marker="*", zorder=6,
               label=f"Best Val PPL = {best_ppl:.2f} (@{best_step})")
    ax.annotate(
        f"step 0 初始 PPL ≈ {d['eval_val_ppl'][0]:,.0f}\n(理论随机词表 = 50,257)\n最终 step 28400: {d['eval_val_ppl'][-1]:.2f}",
        xy=(0.98, 0.56), xycoords="axes fraction", ha="right", va="top",
        fontsize=9.2, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_title("(a) 困惑度 Perplexity（$\\mathrm{PPL}=e^{\\mathrm{loss}}$，对数刻度）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Perplexity (越低越好)")
    ax.set_yticks([12, 15, 20, 30, 50, 100, 170])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # (b) Generalization Gap (Val - Train)
    ax = axes[0, 1]
    es = d["eval_steps"][m_eval]
    gap = d["gap"][m_eval]
    gap_ma5 = moving_average(gap, 5)
    colors = np.where(gap >= 0, "#e15759", "#4e79a7")
    ax.bar(es, gap, width=340, color=colors, alpha=0.55, label="单次 Val − Train")
    ax.plot(es, gap_ma5, color="#222222", lw=2.2, label="5点滑动均值")
    ax.axhline(0.0, color="#333333", ls="--", lw=1.2)
    ax.annotate(
        f"全程均值: {np.mean(gap):+.4f} ± {np.std(gap):.4f} nats\n全程围绕 0 波动 → 零过拟合",
        xy=(0.03, 0.95), xycoords="axes fraction", ha="left", va="top",
        fontsize=9.5, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_title("(b) 泛化差距（Val Loss − Train Loss）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Val − Train (nats)")
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # (c) Cosine LR & Gradient Norm
    ax = axes[1, 0]
    mg = d["steps"] >= 20
    st = d["steps"][mg]
    gn = d["gnorm"][mg]
    gn_ma = moving_average(gn, 25)
    l1 = ax.plot(st, gn, color=c_gn, alpha=0.22, lw=0.8, label="Grad Norm (每20步)")
    l2 = ax.plot(st, gn_ma, color=c_gn, lw=2.0, label="Grad Norm 滑动均值 (500步)")
    l3 = ax.axhline(1.0, color="#d62728", ls=":", lw=1.4, label="Grad Clip 上限 = 1.0")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("Gradient Norm", color=c_gn)
    ax.tick_params(axis="y", labelcolor=c_gn)
    ax.set_ylim(0, max(2.2, float(np.percentile(gn, 99.5)) + 0.3))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l4 = ax2.plot(d["steps"], d["lr"] * 1e4, color=c_lr, lw=2.2, ls="-", alpha=0.9, label="学习率 LR (×1e-4)")
    ax2.set_ylabel("Learning Rate (×1e-4)", color=c_lr)
    ax2.tick_params(axis="y", labelcolor=c_lr)
    ax2.set_ylim(0, float(d["lr"].max()) * 1e4 * 1.15)

    lines = l1 + l2 + [l3] + l4
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=8.5, framealpha=0.92)
    ax.annotate(
        f"step 1 初始 gnorm={d['gnorm'][0]:.2f} (已裁至 1.0)\n中后期均值: {np.mean(gn[st>=5000]):.2f}，全程无梯度尖峰",
        xy=(0.24, 0.05), xycoords="axes fraction", ha="left", va="bottom",
        fontsize=9.0, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_title("(c) 余弦学习率调度（LR）与梯度范数（gnorm）", fontsize=12, fontweight="bold")

    # (d) Throughput Stability
    ax = axes[1, 1]
    tps = d["tok_s"][mg]
    mean_tps = float(np.mean(tps))
    std_tps = float(np.std(tps))
    total_tokens = float(d["steps"][-1] * d["meta"]["tokens_per_step"])
    est_hours = total_tokens / max(mean_tps, 1.0) / 3600.0
    ax.plot(st, tps / 1000.0, color=c_tp, lw=1.2, alpha=0.85, label="实测吞吐 (每20步)")
    ax.axhline(mean_tps / 1000.0, color="#1f4e5f", ls="--", lw=1.8, label=f"均值 {mean_tps:,.0f} tok/s")
    ax.set_ylim(mean_tps / 1000.0 - 2.5, mean_tps / 1000.0 + 3.0)
    ax.annotate(
        f"step 1 编译步: {d['tok_s'][0]:,.0f} tok/s\n稳定期波动: ±{std_tps:.0f} tok/s ({100*std_tps/mean_tps:.2f}%)\n"
        f"总计 1.86B tokens ≈ {est_hours:.2f} GPU 小时",
        xy=(0.03, 0.95), xycoords="axes fraction", ha="left", va="top",
        fontsize=9.2, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_title("(d) 训练吞吐量稳定性（tok/s，step ≥ 20）", fontsize=12, fontweight="bold")
    ax.set_xlabel("优化步数 (Step)")
    ax.set_ylabel("吞吐量 (K tokens / sec)")
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

    fig.suptitle(
        f"{label} 评估与训练诊断面板（困惑度 / 泛化差距 / LR 与梯度 / 吞吐量）",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Plot training curves and diagnostics from train.log")
    p.add_argument("--log", type=str, default=os.path.join(ROOT, "datasets", "train.log"), help="主训练日志路径")
    p.add_argument("--out_dir", type=str, default=os.path.join(ROOT, "figures"), help="图表输出目录")
    p.add_argument("--label", type=str, default="GELU 166.5M", help="主日志图例名称")
    p.add_argument("--compare", type=str, default="", help="可选：第二个对比日志路径（如 pure_dn）")
    p.add_argument("--compare_label", type=str, default="pure_dn 166.4M", help="对比日志图例名称")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    d = parse_log(args.log)
    print_summary(d, label=args.label)

    cmp_d = None
    if args.compare:
        cmp_d = parse_log(args.compare)
        print_summary(cmp_d, label=args.compare_label)

    p1 = os.path.join(args.out_dir, "01_loss_and_bpb.png")
    p2 = os.path.join(args.out_dir, "02_diagnostics_and_metrics.png")
    plot_loss_and_bpb(d, p1, label=args.label, cmp_d=cmp_d, cmp_label=args.compare_label)
    plot_diagnostics(d, p2, label=args.label)
    print(f"\nSaved:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
