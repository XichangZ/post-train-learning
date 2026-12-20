import os
import json
import random
from collections import Counter , defaultdict

import tiktoken
from datasets import load_dataset

MAX_TRAIN_SIZE = 60000
MAX_SEQ_LEN = 512
VAL_SIZE = 1500
SEED = 42
OUT_DIR = "datasets/sft"

os.makedirs(OUT_DIR,exist_ok=True)
enc = tiktoken.get_encoding("gpt2")
ds = load_dataset("exnivo/tinybrain-instruct-sft-200k")["train"]

kept_by_cat = defaultdict(list)
stats = Counter()

for row in ds:
    stats["total"] += 1
    msgs = row.get("messages")

    if not isinstance(msgs,list) or len(msgs) != 2:
        stats["drop_not_single_turn"] += 1
        continue
    if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        stats["drop_bad_roles"] += 1
        continue

    prompt = (msgs[0].get("content") or "").strip()
    response = (msgs[1].get("content") or "").strip()

    if len(prompt) == 0 or len(response) <5:
        stats["drop_empty_or_short"] += 1
        continue
    if "<|endoftext|>" in prompt or "<|endoftext|>" in response:
        stats["drop_has_eot"] += 1
        continue

    full_text = f"User: {prompt}\nAssistant: {response}"
    n_tokens = len(enc.encode(full_text)) + 1

    if(n_tokens) > MAX_SEQ_LEN:
        stats["drop_too_long"] += 1
        continue

    cat = row.get("category") or "unkonwn"
    kept_by_cat[cat].append({
        "prompt":prompt,
        "response":response,
        "category":cat,
        "n_tokens":n_tokens
    }
    )
    stats["kept"] += 1

rng = random.Random(SEED)
train_data,val_data = [],[]
total_kept = stats["kept"]

for cat in sorted(kept_by_cat.keys()):
    items = kept_by_cat[cat]
    rng.shuffle(items)

    ratio = len(items)/total_kept
    n_val = round(VAL_SIZE*ratio)
    n_train = round(MAX_TRAIN_SIZE*ratio)
    val_data.extend(items[:n_val])
    train_data.extend(items[n_val:n_val + n_train])

rng.shuffle(val_data)
rng.shuffle(train_data)

train_path = os.path.join(OUT_DIR,"sft_train.jsonl")
val_path = os.path.join(OUT_DIR,"sft_val.jsonl")

for path,data in [(train_path,train_data),(val_path,val_data)]:
    with open(path,"w",encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item,ensure_ascii=False) + '\n')

for i in range(2):
    print(f"\n[样本 {i}] category={train_data[i]['category']} | tokens={train_data[i]['n_tokens']}")
    print("Prompt  :", train_data[i]["prompt"])
    print("Response:", train_data[i]["response"])