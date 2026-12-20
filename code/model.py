# model.py —— GPT-2 风格 Decoder-only Transformer（SDPA + Weight Tying + GPT-2 初始化）
import inspect
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class CausalSelfAttention(nn.Module):
    """合并 QKV 投影 + PyTorch 原生 FlashAttention/SDPA。"""

    def __init__(self, num_heads, n_embd, dropout):
        super().__init__()
        assert n_embd % num_heads == 0
        self.num_heads = num_heads
        self.head_size = n_embd // num_heads
        self.dropout = dropout

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class SignedDivNorm(nn.Module):
    def __init__(self, n_embd, k_size=8, power=2.0, eps=1.0,
                 beta_init=-0.5, rank=64):
        super().__init__()
        self.k_size, self.power, self.eps, self.rank = k_size, power, eps, rank

        self.conv = nn.Conv1d(n_embd, n_embd, k_size,
                              padding=k_size - 1, groups=n_embd, bias=False)
        w = torch.full((n_embd, 1, k_size), 1.0 / k_size)
        w[::2] = -0.3 / k_size                      # 一半通道负初值
        self.conv.weight.data.copy_(w)

        self.beta = nn.Parameter(torch.full((n_embd,), beta_init))
        if rank > 0:
            self.U = nn.Parameter(torch.randn(n_embd, rank) * 0.02)
            self.V = nn.Parameter(torch.zeros(n_embd, rank))

    def forward(self, x):
        B, T, C = x.shape
        h = x .transpose(1, 2)     # (B,C,T)
        e = h * h
        D = self.conv(e)[..., :T] + self.beta.to(e.dtype).view(1, C, 1)
        if self.rank > 0:
            D = D + ((e.transpose(1, 2) @ self.V) @ self.U.T).transpose(1, 2)

        g = D / (D * D + self.eps ** 2)
        return (h * g).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, n_embd, hidden_size, dropout,
                 use_dn=False, dn_k_size=16, dn_rank=16, dn_beta_init=-0.5):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, hidden_size)
        if use_dn:
            self.act = SignedDivNorm(
                hidden_size, k_size=dn_k_size, beta_init=dn_beta_init, rank=dn_rank
            )
        else:
            self.act = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(hidden_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    def __init__(self, n_embd, num_heads, hidden_size, dropout,
                 use_dn=False, dn_k_size=16, dn_rank=16, dn_beta_init=-0.5):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = CausalSelfAttention(num_heads, n_embd, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(
            n_embd, hidden_size, dropout,
            use_dn=use_dn, dn_k_size=dn_k_size, dn_rank=dn_rank, dn_beta_init=dn_beta_init,
        )

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class nanoModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_embd,
        block_size,
        num_heads,
        hidden_size,
        n_layer,
        dropout,
        grad_checkpoint=False,
        use_dn=False,
        dn_k_size=16,
        dn_rank=16,
        dn_beta_init=-0.5,
    ):
        super().__init__()
        self.block_size = block_size
        self.grad_checkpoint = grad_checkpoint

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                Block(
                    n_embd, num_heads, hidden_size, dropout,
                    use_dn=use_dn, dn_k_size=dn_k_size, dn_rank=dn_rank, dn_beta_init=dn_beta_init,
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lmhead = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight Tying: 输入词表与输出分类头共享权重，省 38.6M 参数并加速收敛
        self.token_embedding_table.weight = self.lmhead.weight

        # GPT-2 标准初始化 + 残差投影按 1/sqrt(2*n_layer) 缩放，防止深层方差爆炸
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        """返回 (总参数量, 非位置嵌入参数量)。"""
        total = sum(p.numel() for p in self.parameters())
        non_pos = total - self.position_embedding_table.weight.numel()
        return total, non_pos

    def configure_optimizers(self, weight_decay, lr, betas, device_type):
        """2D 权重做 weight decay，1D bias/LayerNorm 不做 weight decay。"""
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        return torch.optim.AdamW(
            optim_groups, lr=lr, betas=betas, eps=1e-8, fused=use_fused
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, f"输入序列长 {T} 超过 block_size={self.block_size}"

        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.token_embedding_table(idx) + self.position_embedding_table(pos))

        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.ln_f(x)

        if targets is not None:
            logits = self.lmhead(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        else:
            # 推理时只需最后一个位置的 logits，省 99% lmhead 计算
            logits = self.lmhead(x[:, [-1], :])
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50):
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        if was_training:
            self.train()
        return idx
