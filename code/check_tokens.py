# check_tokens.py —— 校验 build_tokens.py 的产出
import json
import os
import sys
from array import array

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "libs"))
sys.path.insert(0, _HERE)

D = os.path.join(_ROOT, "datasets", "tokens_gpt2_50257")


def main():
    with open(os.path.join(D, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    print("tokenizer : %s | vocab %d | eot %d"
          % (meta["tokenizer"], meta["vocab_size"], meta["eot"]))
    print("docs      : %d" % meta["num_docs"])
    print("tokens    : %d" % meta["total_tokens"])
    print("chars/tok : %s | avg tok/doc: %s"
          % (meta["chars_per_token"], meta["avg_tokens_per_doc"]))
    print("shards    : %d | limit=%s | skipped=%d"
          % (meta["num_shards"], meta["limit"], meta["skipped_rows"]))

    ok = True
    total = 0
    max_id = -1
    eot = 0
    for s in meta["shards"]:
        p = os.path.join(D, s["name"])
        size = os.path.getsize(p)
        if size != s["tokens"] * 2:
            print("!! shard size mismatch: %s %d != %d" % (s["name"], size, s["tokens"] * 2))
            ok = False
        a = array("H")
        with open(p, "rb") as f:
            a.fromfile(f, s["tokens"])
        total += len(a)
        if a:
            m = max(a)
            if m > max_id:
                max_id = m
            eot += a.count(meta["eot"])

    print("file tokens: %d | max id: %d | EOT count: %d" % (total, max_id, eot))

    if total != meta["total_tokens"]:
        print("!! total_tokens does not match files")
        ok = False
    if max_id >= meta["vocab_size"]:
        print("!! token id out of vocab range")
        ok = False
    if eot != meta["num_docs"]:
        print("!! EOT count != num_docs (diff %d)" % (eot - meta["num_docs"]))
        ok = False

    import tokenizer
    first = meta["shards"][0]
    a = array("H")
    with open(os.path.join(D, first["name"]), "rb") as f:
        a.fromfile(f, min(400, first["tokens"]))
    print("\nhead decode:")
    print(repr(tokenizer.tokenizerDecoding(list(a[:400]))))

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
