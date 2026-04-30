# Mini-Transformer

这是一个使用 PyTorch 从零开始实现的一个小型 Transformer（Decoder-only，类似 GPT）的教学/实验项目。它会在 [tiny shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 字符级数据集上进行训练，并能够生成莎士比亚风格的文本。

## 文件结构

为了代码更加清晰和易于维护，项目按功能拆分为了以下几个文件：

- **`config.py`**: 配置文件。包含所有的超参数（如 `batch_size`、`block_size`、网络层数、维度等）以及 GPU/CPU 设备的判定逻辑。
- **`data.py`**: 数据处理模块。负责自动下载 Tiny Shakespeare 文本、构建字符级词表（vocab）、完成字符与数字 ID 的相互转换（`encode`/`decode`），以及提供供模型训练使用的数据加载器（`get_batch` 函数）。
- **`model.py`**: 模型定义模块。单纯包含了 Transformer 模型的核心组件：`Head`（单头注意力）、`MultiHeadAttention`（多头注意力）、`FeedForward`（前馈网络）、`Block`（Transformer 块）以及组合封装好的 `MiniGPT` 模型。
- **`train.py`**: 训练脚本。运行该脚本会自动加载配置好的模型、数据集以及优化器进行训练。它在训练前后集成了权重的自动保存与恢复功能（默认会保存为 `model_ckpt.pt`）。
- **`generate.py`**: 推理生成脚本。运行该脚本会初始化模型并尝试加载 `model_ckpt.pt` 中的训练权重，然后使用当前的模型状态基于给定的上下文自动回归生成文本。

## 快速开始

### 1. 环境依赖
确保你安装了 Python 3 和 PyTorch。推荐使用带有 GPU (CUDA) 的环境运行。
```bash
pip install torch
```

### 2. 训练模型
直接运行训练脚本。第一次运行时，代码会自动下载数据集到当前目录：
```bash
python train.py
```
训练过程中会自动打印出训练集和验证集的 Loss。训练结束后，模型的参数权重会被自动保存到当前目录下的 `model_ckpt.pt` 文件中。
如果中断了训练再次执行 `train.py`，模型会自动检测该权重文件并从中恢复参数以继续训练。

### 3. 生成文本
当你训练好一个模型或者希望使用现有模型生成文本时，可以运行：
```bash
python generate.py
```
它会加载训练好的权重（如果不存在则给出警告并用随机权重生成），并输出一段由模型自回归生成的字符。你可以通过修改 `generate.py` 中 `max_new_tokens` 的参数来调整生成文本的长度。
