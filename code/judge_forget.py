# code/diagnose_forgetting.py —— SFT 后遗忘诊断脚本（Prefill 诱导 + 预训练验证集配对回测）
import math
import random

import numpy as np
import tiktoken
import torch

from data import DEFAULT_DIR, TokenData
from model import nanoModel

BASE_CKPT = "code/ckpt.pt"
SFT_CKPT = "code/sft_best.pt"
DATA_DIR = DEFAULT_DIR  # 默认复用预训练 token 分片目录

EVAL_ITERS = 50         # 与 train.py 保持一致，采样 50 个验证批
EVAL_BATCH_SIZE = 8     # 共评估 50 * 8 * 512 = 204,800 个预训练验证 token
SEED = 1337

# 4 组诱导前缀：直接帮模型把“起跑轨道”铺好，观察它还能不能顺着答下去
PREFILL_CASES = [
    (
        "测试 A：算术拒答诊断（跳过 'I'm not sure'，强行拉回计算轨道）",
        "User: If a store sells apples for $2 each and I buy 7 apples, how much do I pay?\n"
        "Assistant: The total cost is $2 * 7 =",
    ),
    (
        "测试 B：代码格式诊断（强行铺好 Markdown 代码块前缀）",
        "User: Write a short Python function that returns the square of a number.\n"
        "Assistant: Here is the Python function:\n\n```python\ndef square(n):\n",
    ),
    (
        "测试 C：列表格式诊断（强行铺好编号列表开头）",
        "User: List three primary colors as a numbered list.\n"
        "Assistant: Here are three primary colors:\n\n1. Red\n2.",
    ),
    (
        "测试 D：脱离对话模板（纯代码续写，测试是否误触提前停机）",
        'def square(n):\n    """Return the square of a number."""\n    return',
    ),
]


def load_model(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"])
    config["dropout"] = 0.0
    model = nanoModel(**config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def greedy_continue(model, enc, full_prefix: str, device: str, max_new_tokens: int = 80):
    """给定任意完整前缀，用贪心解码续写（遇到 <|endoftext|> 停机）。"""
    input_ids = enc.encode(full_prefix, disallowed_special=())
    idx = torch.tensor([input_ids], dtype=torch.long, device=device)

    use_amp = (device == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    eot_id = enc.eot_token

    gen_ids = []
    hit_eot = False
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(idx_cond)
        next_token = torch.argmax(logits[:, -1, :].float(), dim=-1, keepdim=True)
        tid = next_token.item()
        if tid == eot_id:
            hit_eot = True
            break
        gen_ids.append(tid)
        idx = torch.cat((idx, next_token), dim=1)

    return enc.decode(gen_ids), len(gen_ids), hit_eot


@torch.no_grad()
def eval_on_batches(model, batches, device: str, amp_dtype, use_amp: bool):
    """在完全相同的固定 batch 列表上计算平均交叉熵 Loss。"""
    total_loss = 0.0
    for x, y in batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
        total_loss += loss.item()
    return total_loss / len(batches)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (device == "cuda")
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    enc = tiktoken.get_encoding("gpt2")
    print(f"加载模型中 (device={device}, amp={amp_dtype})...")
    base_model, _ = load_model(BASE_CKPT, device)
    sft_model, _ = load_model(SFT_CKPT, device)

    # ==========================================================================
    # 实验 1：Prefill 强制前缀诱导（区分“行为压制”与“真遗忘”）
    # ==========================================================================
    print("\n" + "=" * 70)
    print("实验 1：Prefill 强制前缀诱导测试（贪心解码）")
    print("=" * 70)
    for title, prefix in PREFILL_CASES:
        base_out, base_n, base_eot = greedy_continue(base_model, enc, prefix, device)
        sft_out, sft_n, sft_eot = greedy_continue(sft_model, enc, prefix, device)

        print(f"\n--- {title} ---")
        print(f"[固定前缀末尾] ...{repr(prefix.splitlines()[-1])}")
        print(f"[纯基座续写] ({base_n} tok | EOT: {base_eot}):")
        print(base_out)
        print(f"[SFT 后续写] ({sft_n} tok | EOT: {sft_eot}):")
        print(sft_out)

    # ==========================================================================
    # 实验 2：预训练验证集配对回测（定量测量灾难性遗忘）
    # ==========================================================================
    print("\n" + "=" * 70)
    print("实验 2：预训练验证集配对回测（相同 50 个 Batch 公平对比）")
    print("=" * 70)
    try:
        block_size = base_model.block_size
        ds = TokenData(data_dir=DATA_DIR, block_size=block_size)
        bytes_per_token = ds.meta["num_bytes_text"] / ds.meta["total_tokens"]
        to_bpb = lambda nats: nats / (math.log(2.0) * bytes_per_token)

        # 先固定种子一次性抽好 50 个 batch，确保 Base 和 SFT 考的完全是同一张卷子（零采样方差）
        random.seed(SEED)
        np.random.seed(SEED)
        val_batches = []
        for _ in range(EVAL_ITERS):
            starts = [ds.val.sample_start(block_size) for _ in range(EVAL_BATCH_SIZE)]
            chunks = [np.asarray(ds.val.get(i, block_size + 1)) for i in starts]
            x = torch.from_numpy(np.stack([c[:-1] for c in chunks]).astype(np.int64))
            y = torch.from_numpy(np.stack([c[1:] for c in chunks]).astype(np.int64))
            val_batches.append((x, y))

        base_loss = eval_on_batches(base_model, val_batches, device, amp_dtype, use_amp)
        sft_loss = eval_on_batches(sft_model, val_batches, device, amp_dtype, use_amp)
        delta = sft_loss - base_loss

        print(f"验证集来源 : {ds.val_source} ({EVAL_ITERS * EVAL_BATCH_SIZE * block_size:,} tokens)")
        print(f"纯基座 (ckpt.pt)    : val_loss = {base_loss:.4f} | PPL = {math.exp(base_loss):.2f} | bpb = {to_bpb(base_loss):.4f}")
        print(f"SFT 后 (sft_best.pt): val_loss = {sft_loss:.4f} | PPL = {math.exp(sft_loss):.2f} | bpb = {to_bpb(sft_loss):.4f}")
        print(f"遗忘增量 (ΔLoss)    : {delta:+.4f} (PPL 变化: {math.exp(sft_loss) - math.exp(base_loss):+.2f})")
    except FileNotFoundError as e:
        print(f"未在 {DATA_DIR} 找到预训练分片，跳过实验 2（若分片在其他路径，修改顶部 DATA_DIR 即可）。\n详情: {e}")


if __name__ == "__main__":
    main()