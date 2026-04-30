import os
import torch

from config import *
from data import vocab_size, encode, decode
from model import MiniGPT

print("Using device:", device)

# 1. 创建模型
model = MiniGPT(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    num_heads=num_heads,
    head_size=head_size,
    num_layers=num_layers,
    dropout=dropout,
).to(device)

# 2. 加载权重
ckpt_path = "model_ckpt.pt"
if os.path.exists(ckpt_path):
    print(f"Loading weights from {ckpt_path}...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
else:
    print(f"Warning: '{ckpt_path}' not found! Generating text using random weights.")

# 3. 生成文本
print("Generating text...")
context = torch.tensor([encode("I")], device=device)
generated_ids = model.generate(
    context,
    max_new_tokens=1000
)[0].tolist()

generated_text = decode(generated_ids)

print("\n================ Generated Text ================\n")
print(generated_text)
