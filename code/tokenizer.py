import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_LIBS = os.path.join(_ROOT, "libs")
_CACHE = os.path.join(_ROOT, "_tik_cache")

# 若工作区自带 tiktoken 缓存，设为默认缓存目录（跨平台可用，离线不报错）
if os.path.isdir(_CACHE):
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", _CACHE)

# 优先使用当前环境安装的 tiktoken（如 Colab Linux）；缺失时再回退到本地 Windows libs/
try:
    import tiktoken
except ImportError:
    if os.path.isdir(_LIBS) and _LIBS not in sys.path:
        sys.path.append(_LIBS)
    import tiktoken

enc = tiktoken.get_encoding("gpt2")

EOT = enc.eot_token
LENTH = enc.n_vocab  # 历史遗留拼写，保留以兼容旧引用
NAME = "gpt2_50257"

def tokenizerEncoding(text):
    return enc.encode_ordinary(text)

def tokenizerEncodingDocs(texts, num_threads=8):
    """批量编码，每篇末尾补 EOT。数据管线用。"""
    return [ids + [EOT] for ids in enc.encode_ordinary_batch(texts, num_threads=num_threads)]

def tokenizerDecoding(ids):
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return enc.decode([i for i in ids if i != EOT], errors="replace")


