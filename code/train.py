# train.py —— 预训练主脚本（支持 Colab T4/L4/A100 与本地 8GB 显卡，自动混合精度 + 断点续训）
import argparse
import math
import os
import random
import time

import numpy as np
import torch

import tokenizer
from data import DEFAULT_DIR, TokenData
from model import nanoModel

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="Pretrain nanoModel on tokenized shards")
    # 路径
    p.add_argument("--data_dir", type=str, default=DEFAULT_DIR, help="token 分片目录")
    p.add_argument("--out_dir", type=str, default=HERE, help="checkpoint 保存目录")
    # 模型结构（~166.5M 参数，含 Weight Tying）
    p.add_argument("--block_size", type=int, default=512, help="上下文窗口长度")
    p.add_argument("--n_embd", type=int, default=768, help="隐藏维度")
    p.add_argument("--num_heads", type=int, default=12, help="注意力头数")
    p.add_argument("--n_layer", type=int, default=18, help="Transformer 层数")
    p.add_argument("--dropout", type=float, default=0.0, help="预训练大语料默认 0.0")
    p.add_argument("--hidden_size", type=int, default=0, help="FFN 隐藏层宽度（0=自动：pure_dn 等参数匹配 2976，GELU 为 4*n_embd）")
    p.add_argument("--gelu", action="store_true", help="切回传统 GELU FFN 基线（默认 pure_dn 替代 GELU）")
    p.add_argument("--dn_k_size", type=int, default=16, help="SignedDivNorm 因果卷积核长度")
    p.add_argument("--dn_rank", type=int, default=16, help="SignedDivNorm 通道低秩耦合秩")
    p.add_argument("--dn_beta_init", type=float, default=-0.5, help="SignedDivNorm 半饱和偏置初值")
    # Batch 与步数（默认有效 batch = 8 * 16 * 512 = 65,536 tokens/step）
    p.add_argument("--batch_size", type=int, default=8, help="微批次大小（T4/L4/A100 可调大至 16/32）")
    p.add_argument("--grad_accum", type=int, default=16, help="梯度累积步数（保持 batch_size*grad_accum=128）")
    p.add_argument("--max_steps", type=int, default=10000, help="总优化步数（10000步 ≈ 655M tokens）")
    # 优化器与学习率调度
    p.add_argument("--lr", type=float, default=5e-4, help="峰值学习率")
    p.add_argument("--min_lr", type=float, default=5e-5, help="余弦退火终点学习率（峰值 10%）")
    p.add_argument("--warmup_steps", type=int, default=300, help="线性预热步数")
    p.add_argument("--weight_decay", type=float, default=0.1, help="2D 权重的 weight decay")
    p.add_argument("--grad_clip", type=float, default=1.0, help="全局梯度范数裁剪上限")
    # 评估、日志与恢复
    p.add_argument("--eval_interval", type=int, default=250, help="每隔多少步评估并保存断点")
    p.add_argument("--eval_iters", type=int, default=50, help="每次评估采样的 batch 数")
    p.add_argument("--log_interval", type=int, default=20, help="每隔多少步打印训练日志")
    p.add_argument("--grad_ckpt", action="store_true", help="开启激活检查点以进一步省显存")
    p.add_argument("--compile", action="store_true", help="开启 torch.compile（L4/A100 推荐）")
    p.add_argument("--fresh", action="store_true", help="忽略已有 ckpt_last.pt，从头训练")
    p.add_argument("--seed", type=int, default=1337, help="随机种子")
    return p.parse_args()


def atomic_save(obj, path):
    """先写临时文件再原子替换，防止 Colab 断连损坏权重。"""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    """线性 Warmup + 余弦退火。"""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 固定随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 设备与混合精度自动适配：Ampere+/Ada/Blackwell 用 BF16，T4/V100 用 FP16+GradScaler
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"device: cuda ({gpu_name}, {vram_gb:.1f} GB) | amp: {amp_dtype}")
    else:
        use_bf16 = False
        amp_dtype = torch.float32
        print("device: cpu (no AMP)")

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    # 加载数据（注意把 block_size 传给 TokenData 以过滤过短的文档段）
    ds = TokenData(data_dir=args.data_dir, block_size=args.block_size)
    assert ds.meta["vocab_size"] == tokenizer.LENTH, (
        "分片词表 %d 与 tokenizer 词表 %d 不匹配" % (ds.meta["vocab_size"], tokenizer.LENTH)
    )
    bytes_per_token = ds.meta["num_bytes_text"] / ds.meta["total_tokens"]
    to_bpb = lambda loss_nats: loss_nats / (math.log(2.0) * bytes_per_token)
    print(f"train tokens: {len(ds.train):,} | val tokens: {len(ds.val):,} ({ds.val_source})")
    print(f"bytes/token: {bytes_per_token:.4f} | expected init loss: {math.log(tokenizer.LENTH):.4f}")

    # 构建模型
    use_dn = not args.gelu
    if args.hidden_size > 0:
        hidden_size = args.hidden_size
    elif use_dn:
        base_ffn = (2 * args.n_embd + 1) * (args.n_embd * 4)
        dn_per_h = 2 * args.n_embd + 1 + args.dn_k_size + 1 + 2 * args.dn_rank
        hidden_size = max(32, (base_ffn // dn_per_h // 32) * 32)
    else:
        hidden_size = args.n_embd * 4

    config = dict(
        vocab_size=tokenizer.LENTH,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        num_heads=args.num_heads,
        block_size=args.block_size,
        dropout=args.dropout,
        hidden_size=hidden_size,
    )
    if use_dn:
        config.update(
            use_dn=True,
            dn_k_size=args.dn_k_size,
            dn_rank=args.dn_rank,
            dn_beta_init=args.dn_beta_init,
        )
    raw_model = nanoModel(**config, grad_checkpoint=args.grad_ckpt).to(device)
    total_params, non_pos_params = raw_model.num_params()
    tokens_per_step = args.batch_size * args.grad_accum * args.block_size
    act_desc = (
        f"pure_dn(H={hidden_size}, k={args.dn_k_size}, r={args.dn_rank}, beta={args.dn_beta_init})"
        if use_dn else f"gelu(H={hidden_size})"
    )
    print(
        f"model params: {total_params / 1e6:.2f}M (non-pos: {non_pos_params / 1e6:.2f}M) | "
        f"{act_desc} | grad_ckpt={args.grad_ckpt}"
    )
    print(
        f"batch: {args.batch_size} x {args.grad_accum} accum x {args.block_size} ctx = "
        f"{tokens_per_step:,} tok/step | total budget: {tokens_per_step * args.max_steps / 1e6:.1f}M tokens"
    )

    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay,
        lr=args.lr,
        betas=(0.9, 0.95),
        device_type=device,
    )

    # 断点续训检查
    best_ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    last_ckpt_path = os.path.join(args.out_dir, "ckpt_last.pt")
    start_step = 0
    best_val = float("inf")

    if not args.fresh and os.path.exists(last_ckpt_path):
        print(f"resuming from {last_ckpt_path} ...")
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("config") != config:
            raise RuntimeError(
                f"ckpt_last.pt 的模型配置与当前参数不一致。\n"
                f"ckpt: {ckpt.get('config')}\ncurr: {config}\n"
                f"若要按新配置从头训练，请加 --fresh"
            )
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val", float("inf")))
        if "rng_py" in ckpt:
            random.setstate(ckpt["rng_py"])
        if "rng_np" in ckpt:
            np.random.set_state(ckpt["rng_np"])
        if "rng_torch" in ckpt:
            torch.set_rng_state(ckpt["rng_torch"].cpu())
        if device == "cuda":
            torch.cuda.manual_seed(args.seed + start_step)
        print(f"resumed at step {start_step} | best_val={best_val:.4f} (bpb={to_bpb(best_val):.4f})")

    model = torch.compile(raw_model) if args.compile else raw_model

    def get_batch(split):
        s = ds.train if split == "train" else ds.val
        starts = [s.sample_start(args.block_size) for _ in range(args.batch_size)]
        chunks = [np.asarray(s.get(i, args.block_size + 1)) for i in starts]
        x = np.stack([c[:-1] for c in chunks]).astype(np.int64)
        y = np.stack([c[1:] for c in chunks]).astype(np.int64)
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)
        if device == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters, device=device)
            for k in range(args.eval_iters):
                X, Y = get_batch(split)
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(X, Y)
                losses[k] = loss.detach()
            out[split] = losses.mean().item()
        model.train()
        return out

    def save_last(done_step, val_loss=None):
        payload = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "config": config,
            "step": done_step,
            "best_val": best_val,
            "val": val_loss if val_loss is not None else best_val,
            "tokens_seen": done_step * tokens_per_step,
            "rng_py": random.getstate(),
            "rng_np": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
        }
        atomic_save(payload, last_ckpt_path)

    # 第 0 步初始 loss 校验（随机权重应接近 ln(50257) ≈ 10.8249）
    if start_step == 0:
        losses = estimate_loss()
        print(
            f"[eval] step     0 | train {losses['train']:.4f} (bpb {to_bpb(losses['train']):.4f}) | "
            f"val {losses['val']:.4f} (bpb {to_bpb(losses['val']):.4f})"
        )
        best_val = losses["val"]

    if start_step >= args.max_steps:
        print(f"已完成 {start_step} >= max_steps ({args.max_steps})，如需继续训练请调大 --max_steps。")
        return

    # 训练主循环
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_log = time.time()
    tokens_since_log = 0
    last_done_step = start_step

    try:
        for step in range(start_step, args.max_steps):
            lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            loss_accum = 0.0
            for _ in range(args.grad_accum):
                xb, yb = get_batch("train")
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(xb, yb)
                    loss = loss / args.grad_accum
                loss_accum += loss.detach().item()
                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            done_step = step + 1
            last_done_step = done_step
            tokens_since_log += tokens_per_step

            if done_step == 1 or done_step % args.log_interval == 0 or done_step == args.max_steps:
                if device == "cuda":
                    torch.cuda.synchronize()
                dt = max(time.time() - t_log, 1e-6)
                tok_s = tokens_since_log / dt
                eta_h = ((args.max_steps - done_step) * tokens_per_step) / max(tok_s, 1.0) / 3600.0
                print(
                    f"step {done_step:5d}/{args.max_steps} | loss {loss_accum:.4f} (bpb {to_bpb(loss_accum):.4f}) | "
                    f"lr {lr:.2e} | gnorm {grad_norm:.2f} | {tok_s:,.0f} tok/s | "
                    f"seen {done_step * tokens_per_step / 1e6:.1f}M | ETA {eta_h:.2f}h",
                    flush=True,
                )
                t_log = time.time()
                tokens_since_log = 0

            if done_step % args.eval_interval == 0 or done_step == args.max_steps:
                losses = estimate_loss()
                val_loss = losses["val"]
                is_best = val_loss < best_val
                if is_best:
                    best_val = val_loss
                    atomic_save(
                        {
                            "model": raw_model.state_dict(),
                            "config": config,
                            "step": done_step,
                            "val": val_loss,
                            "bpb": to_bpb(val_loss),
                            "tokens_seen": done_step * tokens_per_step,
                        },
                        best_ckpt_path,
                    )
                save_last(done_step, val_loss=val_loss)
                tag = " *best*" if is_best else ""
                print(
                    f"[eval] step {done_step:5d} | train {losses['train']:.4f} (bpb {to_bpb(losses['train']):.4f}) | "
                    f"val {val_loss:.4f} (bpb {to_bpb(val_loss):.4f}){tag}",
                    flush=True,
                )
                t_log = time.time()
                tokens_since_log = 0

    except KeyboardInterrupt:
        print(f"\n检测到中断，正在保存当前断点 (step={last_done_step}) ...")
        if last_done_step > start_step:
            save_last(last_done_step)
            print(f"已保存到 {last_ckpt_path}，下次直接重跑即可续训。")
        return

    print(f"训练完成 | best val = {best_val:.4f} (bpb = {to_bpb(best_val):.4f})")


if __name__ == "__main__":
    main()
