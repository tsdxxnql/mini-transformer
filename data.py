import os
import urllib.request
import torch

from config import block_size, batch_size, device

# ----------------------------
# 准备文本数据
# ----------------------------

# 默认使用 tiny Shakespeare 文本
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
filename = "input.txt"

if not os.path.exists(filename):
    print("Downloading dataset...")
    try:
        urllib.request.urlretrieve(url, filename)
    except Exception as e:
        print("Download failed, using fallback text.")
        fallback_text = """
        To be, or not to be, that is the question:
        Whether 'tis nobler in the mind to suffer
        The slings and arrows of outrageous fortune,
        Or to take arms against a sea of troubles.
        """
        with open(filename, "w", encoding="utf-8") as f:
            f.write(fallback_text * 1000)

with open(filename, "r", encoding="utf-8") as f:
    text = f.read()

print("Dataset length:", len(text))

# 字符级词表
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join([itos[i] for i in ids])

data = torch.tensor(encode(text), dtype=torch.long)

# train / val split
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

print("Vocab size:", vocab_size)
print("Example chars:", chars[:20])


def get_batch(split):
    """
    返回一个 batch:
    x: [B, T]
    y: [B, T]
    
    y 是 x 向右移动一位后的目标。
    """
    source = train_data if split == "train" else val_data

    ix = torch.randint(len(source) - block_size, (batch_size,))

    x = torch.stack([
        source[i : i + block_size]
        for i in ix
    ])

    y = torch.stack([
        source[i + 1 : i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)
