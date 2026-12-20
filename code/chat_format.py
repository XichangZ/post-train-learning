import json
import tiktoken
import torch

EOT_ID = 50256
IGNORE_INDEX = -100

def encode_sft_sample(prompt,response,enc,max_seq_size):
    prefix_text = f"User: {prompt}\nAssistant:"
    answer_text = f" {response}"

    prompt_ids = enc.encode(prefix_text)
    answer_ids = enc.encode(answer_text) + [EOT_ID]

    full_ids = (prompt_ids + answer_ids)[:max_seq_size]
    L_p = min(len(prompt_ids),max_seq_size)
    L = len(full_ids)

    padded = full_ids + [EOT_ID]*(max_seq_size-L)

    x = padded[:-1]
    y = padded[1:]
    for i in range(len(y)):
        if i < L_p - 1 or i >= L-1:
            y[i] = IGNORE_INDEX

    return torch.tensor(x,dtype=torch.long) , torch.tensor(y,dtype=torch.long)

if __name__ == "__main__":
    enc = tiktoken.get_encoding("gpt2")
    with open("datasets/sft/sft_train.jsonl", "r", encoding="utf-8") as f:
        sample = json.loads(f.readline())

    x, y = encode_sft_sample(sample["prompt"], sample["response"], enc, max_seq_size=512)
    active = (y != IGNORE_INDEX).nonzero(as_tuple = True)[0]
    start_idx, end_idx = active[0].item(), active[-1].item()
    print(f"x 形状: {tuple(x.shape)} | y 形状: {tuple(y.shape)}")
    print(f"参与算 Loss 的有效 token 数: {len(active)} (位置 {start_idx} ~ {end_idx})\n")
    print(f"{'位置 i':<6} | {'输入 x[i]':<10} | {'目标 y[i]':<10} | {'当前输入词 -> 预测目标词'}")
    print("-" * 68)

    # 打印开关切换前后的关键窗口，肉眼核对边界是否严丝合缝
    for i in range(max(0, start_idx - 5), min(len(x), end_idx + 3)):
        x_tok = repr(enc.decode([x[i].item()]))
        y_tok = "[忽略 -100]" if y[i].item() == IGNORE_INDEX else repr(enc.decode([y[i].item()]))
        print(f"{i:<6} | {x[i].item():<10} | {y[i].item():<10} | {x_tok} -> {y_tok}")

