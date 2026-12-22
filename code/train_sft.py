import torch
import os
import math
import time
import tiktoken
from torch.utils.data import DataLoader

from model import nanoModel
from sft_dataset import SFTDataset

OVERFIT_TEST = False

PRETRAIN_CKPT = "code/ckpt.pt"                
TRAIN_PATH = "datasets/sft/sft_train.jsonl"   
VAL_PATH = "datasets/sft/sft_val.jsonl"       
OUT_CKPT = "code/sft_best.pt"

MAX_SEQ_LEN = 512
BATCH_SIZE = 4
GRAD_CLIP = 1.0
GRAD_CKPT = False
SEED = 42

if OVERFIT_TEST:
    MAX_TRAIN_SAMPLES = 16  
    GRAD_ACCUM = 1          
    EPOCHS = 40             
    LR = 5e-5               
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    DROPOUT = 0.0
    LOG_INTERVAL = 10       
    EVAL_INTERVAL = 999999  
else:
    MAX_TRAIN_SAMPLES = None  
    GRAD_ACCUM = 16           
    EPOCHS = 2                
    LR = 3e-5                 
    MIN_LR = 3e-6             
    WEIGHT_DECAY = 0.01       
    DROPOUT = 0.05            
    LOG_INTERVAL = 20         
    EVAL_INTERVAL = 200

def atomic_save(obj,path):
    tmp = path + ".tmp"
    torch.save(obj,tmp)
    os.replace(tmp,path)

def get_lr(step,warmup_step,max_step,max_lr,min_lr):
    if step <= warmup_step:
        return max_lr*(step + 1)/max(warmup_step,1)
    if step >= max_step:
        return min_lr
    progress = (step - warmup_step)/max(max_step - warmup_step,1)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi*progress))*(max_lr - min_lr)

@torch.no_grad()  
def evaluate(model, val_loader, device, amp_dtype, use_amp):
    model.eval()  # 切到评估模式（关键：自动关闭 Dropout，保证验证结果稳定）
    total_loss = 0.0
    for xb, yb in val_loader:
        # non_blocking=True 配合 DataLoader 的 pin_memory=True，允许 CPU->GPU 异步搬运数据
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        total_loss += loss.item()  #!!! 必须用 .item() 转成普通 Python 浮点数，避免累积计算图张量
    model.train()  
    return total_loss / len(val_loader)

def main():
    torch.manual_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (device == "cuda")
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device == "cuda":
        torch.cuda.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"设备: {torch.cuda.get_device_name(0)} | AMP: {amp_dtype}")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    print(f"正在加载预训练权重: {PRETRAIN_CKPT}")
    ckpt = torch.load(PRETRAIN_CKPT, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"])
    config["dropout"] = DROPOUT

    model = nanoModel(**config, grad_checkpoint=GRAD_CKPT).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"基座加载成功！预训练 step={ckpt.get('step')} | val={ckpt.get('val'):.4f} | config={config}")

    enc = tiktoken.get_encoding("gpt2")
    print("编码ing...")
    train_ds = SFTDataset(TRAIN_PATH, enc, max_seq_size=MAX_SEQ_LEN, max_sample=MAX_TRAIN_SAMPLES)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,                    
        drop_last=True,                  
        pin_memory=(device == "cuda"),  
    )
    val_loader = None
    if not OVERFIT_TEST:
        val_ds = SFTDataset(VAL_PATH, enc, max_seq_size=MAX_SEQ_LEN, max_sample=None)
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE * 2,  
            shuffle=False,                
            drop_last=False,             
            pin_memory=(device == "cuda"),
        )

    total_steps = (len(train_loader) * EPOCHS) // GRAD_ACCUM
    warmup_steps = max(1, int(total_steps * 0.05))  
    print(
        f"模式: {'16条过拟合自检' if OVERFIT_TEST else '全量 SFT'} | "
        f"训练样本: {len(train_ds)} | 总优化步数: {total_steps} (warmup={warmup_steps})"
    )

    optimizer = model.configure_optimizers(
        weight_decay=WEIGHT_DECAY, lr=LR, betas=(0.9, 0.95), device_type=device
    )

    best_val = float("inf")
    if val_loader is not None:
        init_val = evaluate(model, val_loader, device, amp_dtype, use_amp)
        best_val = init_val
        print(f"[eval] step     0 (纯基座) | val_loss {init_val:.4f}")

    model.train()
    optimizer.zero_grad(set_to_none=True)  # set_to_none=True 直接释放梯度张量，比置 0 更省显存更快
    micro_step = 0   # 累计前向/反向了多少个微批（跨 Epoch 连续计数，不浪费末尾余数）
    opt_step = 0     # 累计真正执行了多少次 optimizer.step() 权重更新
    loss_accum = 0.0 
    t0 = time.time()

    for epoch in range(EPOCHS):
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                loss = loss / GRAD_ACCUM #GPU用的

            loss_accum += loss.detach().item() # 给人看的
            scaler.scale(loss).backward()
            micro_step += 1
            if micro_step % GRAD_ACCUM == 0:
                lr = get_lr(opt_step, warmup_steps, total_steps, LR, MIN_LR)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                # 梯度反缩放+ 全局范数裁剪
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                opt_step += 1

                if opt_step == 1 or opt_step % LOG_INTERVAL == 0 or opt_step == total_steps:
                    dt = time.time() - t0
                    print(
                        f"epoch {epoch + 1}/{EPOCHS} | step {opt_step:4d}/{total_steps} | "
                        f"loss {loss_accum:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | {dt:.1f}s",
                        flush=True,
                    )
                    t0 = time.time()
                if val_loader is not None and (opt_step % EVAL_INTERVAL == 0 or opt_step == total_steps):
                    val_loss = evaluate(model, val_loader, device, amp_dtype, use_amp)
                    tag = ""
                    if val_loss < best_val:
                        best_val = val_loss
                        tag = " *best*"
                        atomic_save(
                            {
                                "model": model.state_dict(),
                                "config": config,
                                "step": opt_step,
                                "val_loss": val_loss,
                            },
                            OUT_CKPT,
                        )
                    print(f"[eval] step {opt_step:4d} | val_loss {val_loss:.4f}{tag}", flush=True)
                    t0 = time.time()
                loss_accum = 0.0

    print(
        f"运行结束！"
        f"{'请检查最后 Loss 是否已降到 0.1 以下' if OVERFIT_TEST else f'最优验证集 Loss: {best_val:.4f}，已保存至 {OUT_CKPT}'}"
    )

if __name__ == "__main__":
    main()    
    
    