import os
import time
import torch

from config import *
from data import vocab_size, get_batch, encode, decode
from model import MiniGPT

# ----------------------------
# 1. 创建模型
# ----------------------------

print("Using device:", device)

model = MiniGPT(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    num_heads=num_heads,
    head_size=head_size,
    num_layers=num_layers,
    dropout=dropout,
    num_experts=num_experts if use_moe else 1,
    top_k=top_k if use_moe else 1,
    moe_aux_loss_coef=moe_aux_loss_coef,
).to(device)

moe_tag = f"MoE(experts={num_experts}, top_k={top_k})" if use_moe else "FFN"
print(f"FFN type: {moe_tag}")

num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters: {num_params / 1e6:.3f}M")

ckpt_path = "model_ckpt.pt"
if os.path.exists(ckpt_path):
    print(f"Loading weights from {ckpt_path}...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ----------------------------
# 2. 评估函数
# ----------------------------

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss, _ = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ----------------------------
# 3. 训练
# ----------------------------

start_time = time.time()

for step in range(max_iters + 1):

    if step % eval_interval == 0:
        losses = estimate_loss()
        elapsed = time.time() - start_time
        print(
            f"step {step:4d} | "
            f"train loss {losses['train']:.4f} | "
            f"val loss {losses['val']:.4f} | "
            f"time {elapsed:.1f}s"
        )

    xb, yb = get_batch("train")

    logits, loss, _ = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(f"Saving weights to {ckpt_path}...")
torch.save(model.state_dict(), ckpt_path)
