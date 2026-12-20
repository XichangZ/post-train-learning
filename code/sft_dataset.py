import json
import torch
import tiktoken
from torch.utils.data import Dataset,DataLoader
from chat_format import encode_sft_sample

class SFTDataset(Dataset):
    def __init__(self,jsonl_path,enc,max_seq_size,max_sample):
        xs,ys = [],[]
        with open(jsonl_path,"r",encoding="utf-8") as f:
            for line in f:
                if max_sample is not None and len(xs)>=max_sample:
                    break
                item = json.loads(line)
                x,y = encode_sft_sample(item["prompt"],item["response"],enc,max_seq_size)
                xs.append(x)
                ys.append(y)

        self.x = torch.stack(xs)
        self.y = torch.stack(ys)

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, index):
        return self.x[index],self.y[index]

if __name__ == "__main__":
    enc = tiktoken.get_encoding("gpt2")

    # 自检时先用 max_samples=100 秒级测通；正式训练传入 None 即可加载全部 60,000 条
    ds = SFTDataset("datasets/sft/sft_train.jsonl", enc, max_seq_size=512, max_sample=100)
    loader = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True, pin_memory=True)

    bx, by = next(iter(loader))
    valid_tokens = (by != -100).sum().item()

    print(f"数据集样本总数: {len(ds)}")
    print(f"单个 Batch 输入 bx: shape={tuple(bx.shape)}, dtype={bx.dtype}")
    print(f"单个 Batch 标签 by: shape={tuple(by.shape)}, dtype={by.dtype}")
    print(f"本批次 4 条样本中真正参与算 Loss 的有效 token 数: {valid_tokens} / {by.numel()}")