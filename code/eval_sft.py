import os
import tiktoken
import torch
import torch.nn.functional as F

from model import nanoModel

BASE_CKPT = "code/ckpt.pt"
SFT_CKPT = "code/sft_best.pt"

TEST_PROMPTS = [
    "What is the capital of France?",
    "Explain what overfitting means in machine learning in two sentences.",
    "If a store sells apples for $2 each and I buy 7 apples, how much do I pay?",
    "Write a short Python function that returns the square of a number.",
    "List three primary colors as a numbered list.",
]

def load_model(ckpt_path: str, device: str):
    """自动读取权重文件里的 config 字典，还原同结构 Transformer 并切到推理模式。"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"])
    config["dropout"] = 0.0

    model = nanoModel(**config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()  
    return model, ckpt

@torch.no_grad()  
def generate_reply(
    model,
    enc,
    prompt: str,
    device: str,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    top_k: int = 40,
):
    prefix = f"User: {prompt}\nAssistant:"
    input_ids = enc.encode(prefix, disallowed_special=())
    idx = torch.tensor([input_ids], dtype=torch.long, device=device)
    use_amp = (device == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    eot_id = enc.eot_token
    gen_ids = []   
    stopped_by_eot = False
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]

        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(idx_cond)

        next_logits = logits[:, -1, :].float()

        if temperature <= 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature 
            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(next_logits, dim=-1)                
            next_token = torch.multinomial(probs, num_samples=1)

        token_id = next_token.item()
        
        if token_id == eot_id:
            stopped_by_eot = True
            break

        gen_ids.append(token_id)
        idx = torch.cat((idx, next_token), dim=1)

    reply = enc.decode(gen_ids).strip()
    return reply, len(gen_ids), stopped_by_eot

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = tiktoken.get_encoding("gpt2")

    if not os.path.exists(SFT_CKPT):
        raise FileNotFoundError(
            f"未找到 {SFT_CKPT}。请先在 code/train_sft.py 中将 OVERFIT_TEST 改为 False 并跑完全量 SFT。"
        )

    print(f"正在加载对比模型 (device={device})...")
    base_model, base_ckpt = load_model(BASE_CKPT, device)
    sft_model, sft_ckpt = load_model(SFT_CKPT, device)

    base_val = base_ckpt.get("val", float("nan"))
    sft_val = sft_ckpt.get("val_loss", float("nan"))
    print(f"Base 模型: step={base_ckpt.get('step')} | pretrain_val={base_val:.4f}")
    print(f"SFT  模型: step={sft_ckpt.get('step')} | sft_val_loss={sft_val:.4f}\n")

    # ---- 第一部分：固定 5 题公平对比（统一使用 temperature=0.0 贪心解码）----
    sft_eot_hits = 0
    for i, q in enumerate(TEST_PROMPTS, 1):
        base_ans, base_len, base_eot = generate_reply(base_model, enc, q, device, temperature=0.0)
        sft_ans, sft_len, sft_eot = generate_reply(sft_model, enc, q, device, temperature=0.0)
        sft_eot_hits += int(sft_eot)

        print(f"==================== 题目 {i} ====================")
        print(f"Prompt : {q}")
        print(f"\n[纯基座] (生成 {base_len} tok | 主动停机: {base_eot})")
        print(base_ans)
        print(f"\n[SFT 后] (生成 {sft_len} tok | 主动停机: {sft_eot})")
        print(sft_ans)
        print()

    print(f"=== 汇总：SFT 模型主动触发 <|endoftext|> 停机率 = {sft_eot_hits}/{len(TEST_PROMPTS)} ===\n")

    # ---- 第二部分：交互式自由聊天（改用 temperature=0.7, top_k=40 增加自然度）----
    print("进入交互模式（输入英文问题测试 SFT 模型，输入 q 退出）：")
    while True:
        user_q = input("\nUser> ").strip()
        if not user_q or user_q.lower() in {"q", "quit", "exit"}:
            break
        ans, n_tok, hit_eot = generate_reply(sft_model, enc, user_q, device, temperature=0.7, top_k=40)
        print(f"Assistant> {ans}")
        print(f"  [统计: {n_tok} tokens | 主动停机: {hit_eot}]")


if __name__ == "__main__":
    main()