import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------
# RoPE 旋转位置编码辅助函数
# ----------------------------

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cos(freqs)  # [end, dim//2]
    freqs_sin = torch.sin(freqs)  # [end, dim//2]
    return freqs_cos, freqs_sin

def apply_rotary_emb(xq, xk, freqs_cos, freqs_sin):
    xq_r, xq_i = xq.chunk(2, dim=-1)
    xk_r, xk_i = xk.chunk(2, dim=-1)
    
    freqs_cos = freqs_cos.unsqueeze(0)  # [1, T, dim//2]
    freqs_sin = freqs_sin.unsqueeze(0)  # [1, T, dim//2]
    
    xq_out = torch.cat([xq_r * freqs_cos - xq_i * freqs_sin, xq_i * freqs_cos + xq_r * freqs_sin], dim=-1)
    xk_out = torch.cat([xk_r * freqs_cos - xk_i * freqs_sin, xk_i * freqs_cos + xk_r * freqs_sin], dim=-1)
    
    return xq_out, xk_out


# ----------------------------
# 定义 Transformer 模型
# ----------------------------

class Head(nn.Module):
    """
    单个 self-attention head
    """

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # causal mask: 下三角矩阵，保证当前位置不能看未来 token
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        # RoPE 预计算
        freqs_cos, freqs_sin = precompute_freqs_cis(head_size, block_size)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [B, T, C]
        """
        B, T, C = x.shape

        k = self.key(x)      # [B, T, head_size]
        q = self.query(x)    # [B, T, head_size]
        v = self.value(x)    # [B, T, head_size]

        # Apply RoPE
        q, k = apply_rotary_emb(q, k, self.freqs_cos[:T], self.freqs_sin[:T])

        # attention score
        # q @ k.T: [B, T, head_size] @ [B, head_size, T] -> [B, T, T]
        wei = q @ k.transpose(-2, -1)

        # scale
        wei = wei * (k.shape[-1] ** -0.5)

        # causal mask
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # attention weights
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        # weighted sum of values
        out = wei @ v        # [B, T, head_size]
        return out


class MultiHeadAttention(nn.Module):
    """
    多头注意力
    
    注意：
    num_heads * head_size 不一定必须等于 n_embd。
    这里最后用 self.proj 把拼接后的维度投影回 n_embd，
    这样才能和原输入做 residual connection。
    """

    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout)
            for _ in range(num_heads)
        ])

        concat_dim = num_heads * head_size

        self.proj = nn.Linear(concat_dim, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 每个 head 输出 [B, T, head_size]
        # 拼接后 [B, T, num_heads * head_size]
        out = torch.cat([head(x) for head in self.heads], dim=-1)

        # 投影回 n_embd
        out = self.proj(out)
        out = self.dropout(out)

        return out


class FeedForward(nn.Module):
    """
    Transformer 中的 position-wise MLP
    对每个 token 的向量独立做同样的 MLP
    """

    def __init__(self, n_embd, dropout):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    一个 Transformer block:
    LayerNorm -> MultiHeadAttention -> residual
    LayerNorm -> FeedForward        -> residual
    """

    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()

        self.sa = MultiHeadAttention(
            n_embd=n_embd,
            num_heads=num_heads,
            head_size=head_size,
            block_size=block_size,
            dropout=dropout,
        )

        self.ffwd = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # Pre-LN Transformer
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """
    一个最小版 decoder-only Transformer
    """

    def __init__(
        self,
        vocab_size,
        block_size,
        n_embd,
        num_heads,
        head_size,
        num_layers,
        dropout,
    ):
        super().__init__()

        self.block_size = block_size

        # token embedding: token id -> vector
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # position embedding: position id -> vector (removed for RoPE)
        # self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            Block(
                n_embd=n_embd,
                num_heads=num_heads,
                head_size=head_size,
                block_size=block_size,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        简单初始化，让训练更稳定一点
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        idx:     [B, T]
        targets: [B, T]
        """
        B, T = idx.shape

        if T > self.block_size:
            raise ValueError("Sequence length is larger than block_size.")

        token_emb = self.token_embedding_table(idx)  # [B, T, C]

        # RoPE 已经将位置信息注入到 Attention 的 Query 和 Key 中，因此不再需要绝对位置编码
        x = token_emb                                # [B, T, C]
        x = self.dropout(x)

        x = self.blocks(x)                           # [B, T, C]
        x = self.ln_f(x)                             # [B, T, C]

        logits = self.lm_head(x)                     # [B, T, vocab_size]

        loss = None
        if targets is not None:
            B, T, V = logits.shape

            logits_flat = logits.reshape(B * T, V)
            targets_flat = targets.reshape(B * T)

            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """
        自回归生成文本
        idx: [B, T]
        """
        self.eval()

        for _ in range(max_new_tokens):
            # 如果上下文太长，只保留最后 block_size 个 token
            idx_cond = idx[:, -self.block_size:]

            logits, _ = self(idx_cond)

            # 只看最后一个位置的预测
            logits = logits[:, -1, :]        # [B, vocab_size]

            probs = F.softmax(logits, dim=-1)

            # 按概率采样下一个 token
            idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]

            idx = torch.cat((idx, idx_next), dim=1)

        self.train()
        return idx