import torch
import os
import math
import time
import tiktoken
from torch.utils.data import DataLoader

from model import nanoModel
from sft_dataset import SFTDataset

OVERFIT_TEST = True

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
    """在验证集上完整遍历一轮，返回平均交叉熵 Loss（仅统计非 -100 的回答 token）。"""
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