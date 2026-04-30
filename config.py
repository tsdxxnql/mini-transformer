import torch

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

# 训练配置
batch_size = 64
block_size = 128          # 每次看多少个 token
max_iters = 2000          # 训练步数；想快一点可以改成 500
eval_interval = 200
eval_iters = 50
learning_rate = 3e-4

# 模型配置
n_embd = 128              # token embedding 维度
num_heads = 4
head_size = 32            # 可以不等于 n_embd // num_heads，但这里 4 * 32 = 128
num_layers = 4
dropout = 0.1
