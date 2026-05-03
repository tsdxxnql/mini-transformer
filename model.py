import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List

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

# KV Cache 类型别名：每个 Head 对应一个 (k_cache, v_cache) tuple
# k_cache / v_cache shape: [B, T_cached, head_size]
HeadCache = Tuple[torch.Tensor, torch.Tensor]

class Head(nn.Module):
    """
    单个 self-attention head，支持 KV Cache 增量推理。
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

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[HeadCache] = None,
    ) -> Tuple[torch.Tensor, HeadCache]:
        """
        Args:
            x:        [B, T_new, C]  — 本次输入（prefill 时 T_new=T，decode 时 T_new=1）
            kv_cache: (k_past, v_past) 各 [B, T_past, head_size]，或 None

        Returns:
            out:       [B, T_new, head_size]
            new_cache: (k_full, v_full) 各 [B, T_past+T_new, head_size]
        """
        B, T_new, C = x.shape

        # 计算当前输入的 K/Q/V
        k_new = self.key(x)    # [B, T_new, head_size]
        q_new = self.query(x)  # [B, T_new, head_size]
        v_new = self.value(x)  # [B, T_new, head_size]

        # 确定当前新 token 在序列中的绝对位置（用于 RoPE）
        if kv_cache is not None:
            T_past = kv_cache[0].shape[1]
        else:
            T_past = 0

        # 仅对新 token 应用对应位置的 RoPE
        freqs_cos_new = self.freqs_cos[T_past : T_past + T_new]  # [T_new, head_size//2]
        freqs_sin_new = self.freqs_sin[T_past : T_past + T_new]  # [T_new, head_size//2]
        q_new, k_new = apply_rotary_emb(q_new, k_new, freqs_cos_new, freqs_sin_new)

        # 拼接历史 K/V（如果有 cache）
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k_full = torch.cat([k_past, k_new], dim=1)  # [B, T_past+T_new, head_size]
            v_full = torch.cat([v_past, v_new], dim=1)
        else:
            k_full = k_new
            v_full = v_new

        T_full = k_full.shape[1]  # T_past + T_new

        # attention score: [B, T_new, T_full]
        wei = q_new @ k_full.transpose(-2, -1)
        wei = wei * (k_full.shape[-1] ** -0.5)

        # causal mask：T_new 行 × T_full 列的右下角子矩阵
        # tril[T_past:T_full, :T_full] 保证 query 不看到未来的 key
        causal_mask = self.tril[T_past:T_full, :T_full]  # [T_new, T_full]
        wei = wei.masked_fill(causal_mask == 0, float("-inf"))

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        out = wei @ v_full  # [B, T_new, head_size]

        new_cache: HeadCache = (k_full, v_full)
        return out, new_cache


class MultiHeadAttention(nn.Module):
    """
    多头注意力，支持 KV Cache。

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

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[List[HeadCache]] = None,
    ) -> Tuple[torch.Tensor, List[HeadCache]]:
        """
        Args:
            x:        [B, T_new, C]
            kv_cache: 长度为 num_heads 的列表，每项是 (k_past, v_past)；或 None

        Returns:
            out:       [B, T_new, n_embd]
            new_cache: 长度为 num_heads 的列表
        """
        head_outputs = []
        new_cache: List[HeadCache] = []

        for i, head in enumerate(self.heads):
            h_cache = kv_cache[i] if kv_cache is not None else None
            h_out, h_new_cache = head(x, h_cache)
            head_outputs.append(h_out)
            new_cache.append(h_new_cache)

        # 每个 head 输出 [B, T_new, head_size]，拼接后 [B, T_new, num_heads * head_size]
        out = torch.cat(head_outputs, dim=-1)
        out = self.proj(out)
        out = self.dropout(out)

        return out, new_cache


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
        return self.net(x), None  # aux_loss=None，接口与 MoE 保持一致


# ----------------------------
# Mixture of Experts (Sparse MoE)
# ----------------------------

class Expert(nn.Module):
    """
    单个专家：与 FeedForward 结构相同（4x 扩展），共享 dropout。
    """

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TopKRouter(nn.Module):
    """
    Top-K 门控路由器。

    输入 x: [B, T, C]
    输出:
        gates:     [B, T, top_k]  — 每个 token 分配给各专家的权重（softmax 归一化）
        indices:   [B, T, top_k]  — 每个 token 选中的专家下标
        aux_loss:  标量           — 负载均衡辅助损失
    """

    def __init__(self, n_embd: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(n_embd, num_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        N = B * T  # token 总数

        # logits: [N, num_experts]
        logits = self.gate(x.view(N, C))

        # 选出每个 token 的 Top-K 专家
        topk_logits, indices = logits.topk(self.top_k, dim=-1)  # [N, top_k]
        gates = F.softmax(topk_logits, dim=-1)                  # [N, top_k]

        # ---------- 负载均衡 aux_loss ----------
        # 参考 Switch Transformer / ST-MoE 论文：
        #   L_aux = num_experts * sum_e( f_e * p_e )
        # f_e: 该专家被选中的 token 比例（不可微，用 detach）
        # p_e: 所有 token 的路由 logits 经 softmax 后在专家 e 的均值（可微）
        with torch.no_grad():
            # one-hot: [N, num_experts]
            expert_mask = torch.zeros(N, self.num_experts, device=x.device)
            expert_mask.scatter_(1, indices[:, :1], 1.0)  # 只用 top-1 计算 f_e
            f_e = expert_mask.mean(dim=0)                 # [num_experts]

        p_e = F.softmax(logits, dim=-1).mean(dim=0)       # [num_experts]，可微
        aux_loss = self.num_experts * (f_e * p_e).sum()
        # --------------------------------------

        return gates.view(B, T, self.top_k), indices.view(B, T, self.top_k), aux_loss


class SparseMoE(nn.Module):
    """
    稀疏混合专家层：用 TopKRouter 决定每个 token 发送到哪 K 个专家，
    对专家输出做加权求和，最终形状不变 [B, T, C]。

    forward 返回 (output, aux_loss) 以与 FeedForward 接口保持一致。
    """

    def __init__(
        self,
        n_embd: int,
        num_experts: int,
        top_k: int,
        dropout: float,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.experts = nn.ModuleList(
            [Expert(n_embd, dropout) for _ in range(num_experts)]
        )
        self.router = TopKRouter(n_embd, num_experts, top_k)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T, C]
        Returns:
            out:      [B, T, C]
            aux_loss: 标量
        """
        B, T, C = x.shape
        gates, indices, aux_loss = self.router(x)  # [B,T,K], [B,T,K], scalar

        # 展平到 token 维度
        x_flat = x.view(B * T, C)                  # [N, C]
        gates_flat = gates.view(B * T, self.top_k)  # [N, K]
        idx_flat = indices.view(B * T, self.top_k)  # [N, K]

        out = torch.zeros_like(x_flat)              # [N, C]

        # 按专家分批计算，避免循环 N 次
        for k in range(self.top_k):
            expert_idx = idx_flat[:, k]              # [N] — 每个 token 选的第 k 个专家
            gate_k = gates_flat[:, k].unsqueeze(-1)  # [N, 1]

            for e in range(self.num_experts):
                # 选出发往专家 e 的 token 下标
                mask = (expert_idx == e)             # [N] bool
                if not mask.any():
                    continue
                tokens_e = x_flat[mask]              # [n_e, C]
                expert_out = self.experts[e](tokens_e)  # [n_e, C]
                out[mask] += gate_k[mask] * expert_out

        return out.view(B, T, C), aux_loss


# Block 层的 KV Cache 类型：每个 Block 存一个 MHA 的 cache（List[HeadCache]）
BlockCache = List[HeadCache]

class Block(nn.Module):
    """
    一个 Transformer block:
    LayerNorm -> MultiHeadAttention -> residual
    LayerNorm -> FeedForward / MoE  -> residual
    """

    def __init__(
        self,
        n_embd,
        num_heads,
        head_size,
        block_size,
        dropout,
        # MoE 参数（若 num_experts <= 1 则退化为普通 FFN）
        num_experts: int = 1,
        top_k: int = 1,
    ):
        super().__init__()

        self.sa = MultiHeadAttention(
            n_embd=n_embd,
            num_heads=num_heads,
            head_size=head_size,
            block_size=block_size,
            dropout=dropout,
        )

        if num_experts > 1:
            self.ffwd = SparseMoE(
                n_embd=n_embd,
                num_experts=num_experts,
                top_k=top_k,
                dropout=dropout,
            )
        else:
            self.ffwd = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[BlockCache] = None,
    ) -> Tuple[torch.Tensor, BlockCache, Optional[torch.Tensor]]:
        """
        Args:
            x:        [B, T_new, C]
            kv_cache: 该 Block 的 MHA cache（List[HeadCache]），或 None

        Returns:
            x:         [B, T_new, C]
            new_cache: 更新后的 BlockCache
            aux_loss:  MoE 负载均衡损失（标量），FFN 时为 None
        """
        # Pre-LN Transformer
        sa_out, new_cache = self.sa(self.ln1(x), kv_cache)
        x = x + sa_out
        ffwd_out, aux_loss = self.ffwd(self.ln2(x))
        x = x + ffwd_out
        return x, new_cache, aux_loss


# 整个模型的 KV Cache：每层一个 BlockCache
ModelCache = List[BlockCache]

class MiniGPT(nn.Module):
    """
    一个最小版 decoder-only Transformer，支持 KV Cache 推理 + 可选 Sparse MoE。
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
        # MoE 参数
        num_experts: int = 1,
        top_k: int = 1,
        moe_aux_loss_coef: float = 0.01,
    ):
        super().__init__()

        self.block_size = block_size

        # token embedding: token id -> vector
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # position embedding: position id -> vector (removed for RoPE)
        # self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.dropout = nn.Dropout(dropout)

        self.moe_aux_loss_coef = moe_aux_loss_coef

        self.blocks = nn.ModuleList([
            Block(
                n_embd=n_embd,
                num_heads=num_heads,
                head_size=head_size,
                block_size=block_size,
                dropout=dropout,
                num_experts=num_experts,
                top_k=top_k,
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

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kv: Optional[ModelCache] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], ModelCache]:
        """
        Args:
            idx:      [B, T]  — 输入 token ids（有 KV Cache 时 T=1）
            targets:  [B, T]  — 训练目标（推理时为 None）
            past_kv:  各层历史 KV Cache；None 表示首次前向（prefill）

        Returns:
            logits:   [B, T, vocab_size]
            loss:     标量 or None
            new_kv:   更新后的 ModelCache（供下一步使用）
        """
        B, T = idx.shape

        # 有 KV Cache 时，序列长度检查基于总长度
        if past_kv is not None:
            T_past = past_kv[0][0][0].shape[1]  # layer0 -> head0 -> k_cache -> T_past
        else:
            T_past = 0

        if T_past + T > self.block_size:
            raise ValueError(
                f"Total sequence length ({T_past + T}) exceeds block_size ({self.block_size})."
            )

        token_emb = self.token_embedding_table(idx)  # [B, T, C]

        # RoPE 已经将位置信息注入到 Attention 的 Query 和 Key 中，因此不再需要绝对位置编码
        x = token_emb  # [B, T, C]
        x = self.dropout(x)

        new_kv: ModelCache = []
        total_aux_loss = torch.tensor(0.0, device=x.device)
        for i, block in enumerate(self.blocks):
            layer_cache = past_kv[i] if past_kv is not None else None
            x, layer_new_cache, aux_loss = block(x, layer_cache)
            new_kv.append(layer_new_cache)
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss

        x = self.ln_f(x)                      # [B, T, C]
        logits = self.lm_head(x)              # [B, T, vocab_size]

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            logits_flat = logits.reshape(B * T, V)
            targets_flat = targets.reshape(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
            # 加入负载均衡辅助损失（仅训练时）
            loss = loss + self.moe_aux_loss_coef * total_aux_loss

        return logits, loss, new_kv

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """
        使用 KV Cache 的自回归生成。

        Prefill 阶段：一次性处理整个 prompt，建立 KV Cache。
        Decode 阶段：每步只输入 1 个新 token，利用缓存的 K/V。

        Args:
            idx:            [B, T]  — 初始 prompt token ids
            max_new_tokens: 要生成的新 token 数量

        Returns:
            idx: [B, T + max_new_tokens]
        """
        self.eval()

        # ── Prefill ──────────────────────────────────────────────────
        # 如果 prompt 超过 block_size，截断到最后 block_size 个 token
        idx_cond = idx[:, -self.block_size:]
        logits, _, past_kv = self(idx_cond)          # 建立 KV Cache

        # 采样第一个新 token
        next_token_logits = logits[:, -1, :]         # [B, vocab_size]
        probs = F.softmax(next_token_logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]
        idx = torch.cat((idx, idx_next), dim=1)

        # ── Decode（增量，每步只计算 1 个 token）────────────────────
        for _ in range(max_new_tokens - 1):
            # 检查 cache 长度是否快满，满了则不能继续（或可重置）
            T_cached = past_kv[0][0][0].shape[1]
            if T_cached >= self.block_size:
                # Cache 已满：回退到无 cache 的滑窗模式
                idx_cond = idx[:, -self.block_size:]
                logits, _, past_kv = self(idx_cond)
            else:
                # 只输入最新的 1 个 token，复用历史 KV
                logits, _, past_kv = self(idx_next, past_kv=past_kv)

            next_token_logits = logits[:, -1, :]
            probs = F.softmax(next_token_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        self.train()
        return idx