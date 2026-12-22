# sample.py —— 加载训练好的权重进行文本生成
import argparse
import os
import torch

import tokenizer
from model import nanoModel

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description="Generate text from trained nanoModel")
    p.add_argument("--ckpt", type=str, default=os.path.join(HERE, "ckpt.pt"), help="权重路径")
    p.add_argument("--prompt", type=str, default="Your favorite football team is", help="提示词")
    p.add_argument("--max_new_tokens", type=int, default=300, help="生成 token 数")
    p.add_argument("--temperature", type=float, default=0.8, help="采样温度")
    p.add_argument("--top_k", type=int, default=50, help="Top-K 截断")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)

    m = nanoModel(**ckpt["config"]).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()

    bpb_str = f"  bpb={ckpt['bpb']:.4f}" if "bpb" in ckpt else ""
    print(f"loaded: step={ckpt['step']}  val={ckpt['val']:.4f}{bpb_str}")

    ids = [tokenizer.tokenizerEncoding(args.prompt)]
    idx = torch.tensor(ids, dtype=torch.long, device=device)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
        out = m.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    print(tokenizer.tokenizerDecoding(out[0].tolist()))


if __name__ == "__main__":
    main()
