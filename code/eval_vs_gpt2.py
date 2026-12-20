# eval_vs_gpt2.py —— 官方 GPT-2 Small (124M) vs GELU (166.5M) vs pure_DN (166.4M) 五大基准同卷对决
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

# 禁用 Xet 通道，避免本地代理下 cas-server.xethub.hf.co 超时
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import tokenizer
from data import TokenData
from model import nanoModel

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

BENCH_CACHE = os.path.join(ROOT, "datasets", "benchmarks")


# ==============================================================================
# 1. 官方 OpenAI GPT-2 Small (124M) 精确加载器（保留 c_attn.bias 与 Conv1D 转置）
# ==============================================================================
class GPT2CausalSelfAttention(nn.Module):
    def __init__(self, n_embd=768, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = n_embd // num_heads
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class GPT2MLP(nn.Module):
    def __init__(self, n_embd=768):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=True)

    def forward(self, x):
        return self.c_proj(self.act(self.c_fc(x)))


class GPT2Block(nn.Module):
    def __init__(self, n_embd=768, num_heads=12):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, eps=1e-5)
        self.attn = GPT2CausalSelfAttention(n_embd, num_heads)
        self.ln_2 = nn.LayerNorm(n_embd, eps=1e-5)
        self.mlp = GPT2MLP(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class OfficialGPT2(nn.Module):
    def __init__(self, vocab_size=50257, n_embd=768, n_layer=12, num_heads=12, block_size=1024):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.h = nn.ModuleList([GPT2Block(n_embd, num_heads) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, eps=1e-5)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.h:
            x = blk(x)
        x = self.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            return logits, None
        return self.lm_head(x[:, [-1], :]), None


def load_official_gpt2(device):
    print("Downloading / loading openai-community/gpt2 (pytorch_model.bin)...")
    bin_path = hf_hub_download(repo_id="openai-community/gpt2", filename="pytorch_model.bin")
    try:
        hf_sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    except Exception:
        hf_sd = torch.load(bin_path, map_location="cpu", weights_only=False)

    transpose_suffixes = (
        "attn.c_attn.weight",
        "attn.c_proj.weight",
        "mlp.c_fc.weight",
        "mlp.c_proj.weight",
    )
    mapped = {}
    for k, v in hf_sd.items():
        if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
            continue
        # 兼容可能带 transformer. 前缀的权重
        nk = k[len("transformer."):] if k.startswith("transformer.") else k
        if nk.endswith(transpose_suffixes):
            v = v.t().contiguous()
        mapped[nk] = v
    mapped["lm_head.weight"] = mapped["wte.weight"]

    m = OfficialGPT2()
    missing, unexpected = m.load_state_dict(mapped, strict=False)
    assert not missing and not unexpected, f"GPT-2 权重键不匹配! missing={missing}, unexpected={unexpected}"
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Official GPT-2 loaded cleanly: {n_params:,} ({n_params/1e6:.2f}M) params")
    m = m.to(device).eval()

    # Sanity check: Paris is the capital city of -> France
    ids = tokenizer.tokenizerEncoding("Paris is the capital city of")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        lg, _ = m(idx)
    probs = F.softmax(lg[0, -1, :].float(), dim=-1)
    top_p, top_id = torch.topk(probs, 3)
    top_str = [(tokenizer.tokenizerDecoding([int(i)]), round(float(p), 3)) for p, i in zip(top_p, top_id)]
    print(f"  GPT-2 sanity check 'Paris is the capital city of' -> top3: {top_str}")
    return m


# ==============================================================================
# 2. 数据集下载与本地 JSON 缓存（无需 pyarrow/datasets 库）
# ==============================================================================
def _fetch_json(url, retries=4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-eval-vs-gpt2/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 1.5 * (2 ** attempt)
            print(f"  [retry {attempt+1}/{retries}] {e} -> sleeping {wait:.1f}s")
            time.sleep(wait)


def fetch_hf_rows(dataset, config, split, cache_name, max_rows=None):
    os.makedirs(BENCH_CACHE, exist_ok=True)
    cache_path = os.path.join(BENCH_CACHE, cache_name)
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        print(f"[cache] {cache_name}: {len(rows)} rows")
        return rows

    base = (
        "https://datasets-server.huggingface.co/rows?"
        + urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split})
    )
    meta = _fetch_json(f"{base}&offset=0&length=1")
    total = int(meta["num_rows_total"])
    target = min(total, max_rows) if max_rows is not None else total
    print(f"[fetch] {dataset}/{config}/{split}: {target} / {total} rows...")

    offsets = list(range(0, target, 100))

    def get_page(off):
        length = min(100, target - off)
        res = _fetch_json(f"{base}&offset={off}&length={length}")
        return [(r["row_idx"], r["row"]) for r in res["rows"]]

    collected = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for page in ex.map(get_page, offsets):
            collected.extend(page)

    collected.sort(key=lambda x: x[0])
    rows = [r for _, r in collected]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f"  saved {len(rows)} rows -> {cache_path}")
    return rows


def load_wikitext103_test():
    rows = fetch_hf_rows("Salesforce/wikitext", "wikitext-103-raw-v1", "test", "wikitext103_test.json")
    full_text = "\n".join(r["text"] for r in rows if r.get("text"))
    toks = tokenizer.tokenizerEncoding(full_text)
    bpt = len(full_text.encode("utf-8")) / len(toks)
    print(f"  WikiText-103 test: {len(toks):,} tokens | bytes/token={bpt:.4f}")
    return np.array(toks, dtype=np.int64), bpt


def load_lambada_openai():
    os.makedirs(BENCH_CACHE, exist_ok=True)
    path = hf_hub_download(
        repo_id="EleutherAI/lambada_openai",
        filename="data/lambada_test_en.jsonl",
        repo_type="dataset",
    )
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"].strip()
            idx = text.rfind(" ")
            if idx <= 0:
                continue
            prefix = text[:idx]
            target = text[idx:]  # 保留前导空格，符合 GPT-2 BPE
            p_ids = tokenizer.tokenizerEncoding(prefix)
            t_ids = tokenizer.tokenizerEncoding(target)
            if not t_ids:
                continue
            if len(p_ids) + len(t_ids) > 512:
                p_ids = p_ids[-(512 - len(t_ids)):]
            items.append((p_ids, t_ids))
    print(f"  LAMBADA OpenAI test: {len(items):,} examples")
    return items


def _clean_hellaswag(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


def load_hellaswag_val(limit=1000):
    rows = fetch_hf_rows("Rowan/hellaswag", "default", "validation", f"hellaswag_val_{limit}.json", max_rows=limit)
    items = []
    for r in rows:
        ctx = _clean_hellaswag(r["ctx"])
        endings = [" " + _clean_hellaswag(e) for e in r["endings"]]
        gold = int(r["label"])
        items.append((ctx, endings, gold))
    print(f"  HellaSwag val: {len(items):,} examples")
    return items


def load_arc_easy_test():
    rows = fetch_hf_rows("allenai/ai2_arc", "ARC-Easy", "test", "arc_easy_test.json")
    items = []
    for r in rows:
        prompt = f"Question: {r['question'].strip()}\nAnswer:"
        labels = r["choices"]["label"]
        texts = [" " + t.strip() for t in r["choices"]["text"]]
        gold = labels.index(r["answerKey"])
        items.append((prompt, texts, gold))
    print(f"  ARC-Easy test: {len(items):,} examples")
    return items


# ==============================================================================
# 3. 统一评测引擎（全部固定 block_size <= 512，BF16，右侧填充严格因果）
# ==============================================================================
@torch.no_grad()
def eval_val_bin(model, batches, device, amp_dtype, bpt):
    model.eval()
    losses = []
    for xb, yb in batches:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
            logits, _ = model(xb, xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), yb.view(-1))
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    return {
        "loss": mean_loss,
        "bpb": mean_loss / (math.log(2.0) * bpt),
        "ppl": math.exp(mean_loss),
    }


@torch.no_grad()
def eval_lm_chunks(model, token_ids, bpt, device, amp_dtype, block_size=512, batch_size=8):
    model.eval()
    n_blocks = (len(token_ids) - 1) // block_size
    total_nll = 0.0
    total_toks = 0
    for start_b in range(0, n_blocks, batch_size):
        end_b = min(n_blocks, start_b + batch_size)
        xs, ys = [], []
        for b in range(start_b, end_b):
            lo = b * block_size
            xs.append(token_ids[lo : lo + block_size])
            ys.append(token_ids[lo + 1 : lo + block_size + 1])
        xb = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        yb = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
            logits, _ = model(xb, xb)
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), yb.view(-1), reduction="sum")
        total_nll += float(nll.item())
        total_toks += yb.numel()
    mean_loss = total_nll / total_toks
    return {
        "loss": mean_loss,
        "bpb": mean_loss / (math.log(2.0) * bpt),
        "ppl": math.exp(mean_loss),
        "tokens": total_toks,
    }


@torch.no_grad()
def eval_lambada(model, items, device, amp_dtype, batch_size=16):
    model.eval()
    correct = 0
    word_nlls = []
    # 按长度排序减少右侧填充浪费
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1]))
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        seqs = [items[i][0] + items[i][1] for i in idxs]
        max_len = max(len(seq) for seq in seqs)
        xb = torch.full((len(seqs), max_len), tokenizer.EOT, dtype=torch.long)
        for bi, seq in enumerate(seqs):
            xb[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
            logits, _ = model(xb, xb)
        logits = logits.float()
        for bi, orig_i in enumerate(idxs):
            p_ids, t_ids = items[orig_i]
            p_len, t_len = len(p_ids), len(t_ids)
            # 位置 p_len-1 .. p_len+t_len-2 预测 t_ids[0..t_len-1]
            pred_logits = logits[bi, p_len - 1 : p_len + t_len - 1, :]
            tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
            nll = F.cross_entropy(pred_logits, tgt, reduction="sum").item()
            word_nlls.append(nll)
            preds = pred_logits.argmax(dim=-1)
            if torch.equal(preds, tgt):
                correct += 1
    acc = 100.0 * correct / len(items)
    ppl = math.exp(float(np.mean(word_nlls)))
    return {"acc": acc, "ppl": ppl, "n": len(items)}


@torch.no_grad()
def eval_mc(model, items, device, amp_dtype, batch_size=24):
    """多选题零样本评测：返回 acc（原始总 NLL）与 acc_norm（按字符长度归一化，lm-eval 标准）。"""
    model.eval()
    flat = []  # (item_idx, choice_idx, p_ids, c_ids, char_len)
    for ii, (prompt, choices, _) in enumerate(items):
        p_ids = tokenizer.tokenizerEncoding(prompt)
        for ci, ch in enumerate(choices):
            c_ids = tokenizer.tokenizerEncoding(ch)
            if not c_ids:
                c_ids = [tokenizer.EOT]
            # 截断过长前缀，确保总长 <= 512
            p_use = p_ids[-(512 - len(c_ids)):] if len(p_ids) + len(c_ids) > 512 else p_ids
            flat.append((ii, ci, p_use, c_ids, max(len(ch.strip()), 1)))

    # 按总长度排序减少填充
    order = sorted(range(len(flat)), key=lambda i: len(flat[i][2]) + len(flat[i][3]))
    scores_sum = [{} for _ in range(len(items))]
    scores_norm = [{} for _ in range(len(items))]

    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        seqs = [flat[i][2] + flat[i][3] for i in idxs]
        max_len = max(len(seq) for seq in seqs)
        xb = torch.full((len(seqs), max_len), tokenizer.EOT, dtype=torch.long)
        for bi, seq in enumerate(seqs):
            xb[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
            logits, _ = model(xb, xb)
        logits = logits.float()
        for bi, fi in enumerate(idxs):
            ii, ci, p_use, c_ids, char_len = flat[fi]
            p_len, c_len = len(p_use), len(c_ids)
            pred_logits = logits[bi, p_len - 1 : p_len + c_len - 1, :]
            tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
            nll_sum = float(F.cross_entropy(pred_logits, tgt, reduction="sum").item())
            scores_sum[ii][ci] = nll_sum
            scores_norm[ii][ci] = nll_sum / char_len

    c_raw = 0
    c_norm = 0
    for ii, (_, _, gold) in enumerate(items):
        pred_raw = min(scores_sum[ii], key=scores_sum[ii].get)
        pred_norm = min(scores_norm[ii], key=scores_norm[ii].get)
        c_raw += int(pred_raw == gold)
        c_norm += int(pred_norm == gold)
    return {
        "acc": 100.0 * c_raw / len(items),
        "acc_norm": 100.0 * c_norm / len(items),
        "n": len(items),
    }


# ==============================================================================
# 4. 绘制三模型五大基准对比图
# ==============================================================================
def plot_benchmark(results, out_path):
    models = ["GPT-2 Small (124M)", "GELU (166.5M)", "pure_DN (166.4M)"]
    keys = ["gpt2_124m", "gelu_166m", "pure_dn_166m"]
    colors = ["#4c78a8", "#f58518", "#e45756"]

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.0), dpi=180, constrained_layout=True)

    # (a) Language Modeling PPL (lower is better)
    ax = axes[0]
    lm_tasks = [("val.bin (524K 域内)", "val_bin"), ("WikiText-103 test (域外)", "wikitext103")]
    x = np.arange(len(lm_tasks))
    w = 0.25
    for mi, (mname, mk, col) in enumerate(zip(models, keys, colors)):
        ppls = [results[mk][tk]["ppl"] for _, tk in lm_tasks]
        bpbs = [results[mk][tk]["bpb"] for _, tk in lm_tasks]
        bars = ax.bar(x + (mi - 1) * w, ppls, width=w, color=col, alpha=0.90, label=mname)
        for bar, ppl, bpb in zip(bars, ppls, bpbs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                ppl + 0.8,
                f"{ppl:.2f}\n({bpb:.3f})",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in lm_tasks], fontsize=10.5)
    ax.set_ylabel("Perplexity PPL（越低越好）\n括号内为 BPB", fontsize=10)
    ax.set_ylim(0, max(results[mk][tk]["ppl"] for mk in keys for _, tk in lm_tasks) * 1.24)
    ax.set_title("(a) 语言建模困惑度（统一窗口 T=512，越低越好）", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.94)

    # (b) Downstream Zero-Shot Accuracy (higher is better)
    ax = axes[1]
    ds_tasks = [
        ("LAMBADA\n(末词精确匹配)", "lambada", "acc"),
        ("HellaSwag (1k)\n(acc_norm)", "hellaswag", "acc_norm"),
        ("ARC-Easy (全量)\n(acc)", "arc_easy", "acc"),
    ]
    x = np.arange(len(ds_tasks))
    w = 0.25
    for mi, (mname, mk, col) in enumerate(zip(models, keys, colors)):
        accs = [results[mk][tk][metric] for _, tk, metric in ds_tasks]
        bars = ax.bar(x + (mi - 1) * w, accs, width=w, color=col, alpha=0.90, label=mname)
        for bar, acc in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                acc + 0.8,
                f"{acc:.1f}%",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold",
            )
    ax.plot([0.55, 2.45], [25.0, 25.0], color="#666666", ls="--", lw=1.3, label="4选1 随机基线 (25.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in ds_tasks], fontsize=10.0)
    ax.set_ylabel("Zero-Shot 准确率 (%，越高越好)", fontsize=10)
    ax.set_ylim(0, max(results[mk][tk][metric] for mk in keys for _, tk, metric in ds_tasks) * 1.24)
    ax.set_title("(b) Zero-Shot 下游常识与长程推理基准（越高越好）", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.94)

    fig.suptitle(
        "同卷评测：官方 GPT-2 Small (124M, ~10B+ tok) vs 自训 GELU (166.5M, 1.86B tok) vs pure_DN (166.4M, 1.86B tok)",
        fontsize=13.2, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP dtype: {amp_dtype}")

    # 准备 5 个基准数据
    print("\n=== Preparing 5 Benchmarks ===")
    ds = TokenData(block_size=512)
    val_bpt = ds.meta["num_bytes_text"] / ds.meta["total_tokens"]
    rng = random.Random(2026)
    n_val = len(ds.val)
    val_batches = []
    for _ in range(256):
        starts = [rng.randrange(0, n_val - 513) for _ in range(4)]
        chunks = [np.asarray(ds.val.get(i, 513)) for i in starts]
        val_batches.append((
            torch.from_numpy(np.stack([c[:-1] for c in chunks]).astype(np.int64)),
            torch.from_numpy(np.stack([c[1:] for c in chunks]).astype(np.int64)),
        ))
    print(f"  val.bin fixed: {len(val_batches)*4*512:,} tokens | bytes/token={val_bpt:.4f}")

    wt_toks, wt_bpt = load_wikitext103_test()
    lambada_items = load_lambada_openai()
    hellaswag_items = load_hellaswag_val(limit=1000)
    arc_items = load_arc_easy_test()

    model_specs = [
        ("gpt2_124m", "Official GPT-2 Small (124M)", None),
        ("gelu_166m", "GELU Baseline (166.53M)", os.path.join(ROOT, "datasets", "GELU", "ckpt.pt")),
        ("pure_dn_166m", "pure_DN Plan C (166.39M)", os.path.join(ROOT, "datasets", "pure_DN", "ckpt.pt")),
    ]

    results = {}
    for mk, mtitle, ckpt_path in model_specs:
        print(f"\n=== Evaluating {mtitle} ===")
        t0 = time.time()
        if ckpt_path is None:
            model = load_official_gpt2(device)
        else:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = nanoModel(**ck["config"]).to(device)
            model.load_state_dict(ck["model"])
            model.eval()
            del ck

        r_val = eval_val_bin(model, val_batches, device, amp_dtype, val_bpt)
        print(f"  [1/5] val.bin (524K) : loss={r_val['loss']:.4f} | bpb={r_val['bpb']:.4f} | ppl={r_val['ppl']:.2f}")

        r_wt = eval_lm_chunks(model, wt_toks, wt_bpt, device, amp_dtype, block_size=512, batch_size=8)
        print(f"  [2/5] WikiText-103   : loss={r_wt['loss']:.4f} | bpb={r_wt['bpb']:.4f} | ppl={r_wt['ppl']:.2f}")

        r_lam = eval_lambada(model, lambada_items, device, amp_dtype, batch_size=16)
        print(f"  [3/5] LAMBADA (5153) : acc={r_lam['acc']:.2f}% | word_ppl={r_lam['ppl']:.2f}")

        r_hs = eval_mc(model, hellaswag_items, device, amp_dtype, batch_size=16)
        print(f"  [4/5] HellaSwag (1k) : acc={r_hs['acc']:.2f}% | acc_norm={r_hs['acc_norm']:.2f}%")

        r_arc = eval_mc(model, arc_items, device, amp_dtype, batch_size=24)
        print(f"  [5/5] ARC-Easy (2376): acc={r_arc['acc']:.2f}% | acc_norm={r_arc['acc_norm']:.2f}%")

        print(f"  Done {mtitle} in {time.time() - t0:.1f}s")
        results[mk] = {
            "title": mtitle,
            "val_bin": r_val,
            "wikitext103": r_wt,
            "lambada": r_lam,
            "hellaswag": r_hs,
            "arc_easy": r_arc,
        }
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = os.path.join(ROOT, "figures_dn_vs_gelu")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "vs_gpt2_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    fig_path = os.path.join(out_dir, "04_vs_gpt2_benchmark.png")
    plot_benchmark(results, fig_path)
    print(f"\nALL DONE in {time.time() - t_all:.1f}s!\n  JSON: {json_path}\n  PNG : {fig_path}")


if __name__ == "__main__":
    main()
