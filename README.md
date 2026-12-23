# CS336 Assignment 1 · 从零实现 Transformer 语言模型

[Stanford CS336](https://github.com/stanford-cs336/assignment1-basics) · Spring 2026 · [Assignment 1 (Basics) 作业说明 · v26.0.3](cs336_assignment1_basics.pdf) · [许可证](LICENSE)

这个项目用 PyTorch 的基础张量运算实现了一个自回归语言模型。从原始文本开始，先训练字节级 BPE 分词器，再用手写的 AdamW 优化器训练 Transformer，最后用温度调节和 top-p 采样续写故事。

模型有约 **2,270 万个参数**。在 TinyStories 上训练 **40,000 步**后，最后一次抽样验证的平均交叉熵为 **1.4148**。下面是用最终 checkpoint 生成的故事开头，粗体部分是提示词。

> **Once upon a time**, there was a big dog named Max. Max was a good dog who liked to help his family. One day, Max saw a small cat stuck in a tree. Max wanted to help the cat, so he thought of a plan.

[快速开始](#快速开始) · [代码导览](#代码导览) · [实验结果](#实验结果) · [复现训练与生成](#复现训练与生成) · [分词器实现](#分词器实现) · [测试情况](#测试情况)

## 快速开始

需要 [uv](https://github.com/astral-sh/uv#installation) 和 Python 3.12 或 3.13。以下命令使用 Bash，Windows 可在 Git Bash 中运行。安装依赖后，下面的例子只用 CPU 和仓库自带的[小语料](tests/fixtures/corpus.en)，无需下载训练集或模型权重。

```bash
git clone https://github.com/Hex-Link/CS336-assignment1-basics.git
cd CS336-assignment1-basics
uv sync --locked
```

先训练一个词表大小为 500 的分词器，检查包含中文和特殊 token 的文本能否原样还原，再把编码结果送进一个随机初始化的两层模型。

```bash
uv run python -X utf8 - <<'PY'
import torch
from cs336_basics.module import TransformerLM
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train_bpe import train_bpe

special = ["<|endoftext|>"]
vocab, merges = train_bpe("tests/fixtures/corpus.en", 500, special, num_process=1)
tokenizer = Tokenizer(vocab, merges, special)
text = "Hello, CS336! 你好<|endoftext|>"
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text

model = TransformerLM(
    vocab_size=len(vocab), context_length=64, d_model=32,
    num_heads=4, num_layers=2, d_ff=96, rope_theta=10000.0,
)
logits = model(torch.tensor([ids]))
print(len(vocab), len(merges), tuple(logits.shape))
PY
```

预期输出为 `500 243 (1, 18, 500)`。词表包含 1 个特殊 token、256 个单字节 token 和 243 个合并产生的 token。模型对这条序列的 18 个位置各输出 500 个分数，分别对应下一个 token 的候选项。

## 代码导览

| 阶段 | 关键操作 | 代码入口 |
| --- | --- | --- |
| 训练分词器 | 按文档分块并行统计词频，用反向索引和最大堆更新 BPE 合并规则 | [train_bpe.py](cs336_basics/train_bpe.py) |
| 编码语料 | 识别特殊 token，按合并顺序编码，分片写入一维 `uint16` 数组 | [tokenizer.py](cs336_basics/tokenizer.py) · [prepare_tinystories.py](cs336_basics/prepare_tinystories.py) |
| 采样训练数据 | 随机抽取连续窗口。若输入为 `tokens[i:i+S]`，目标为 `tokens[i+1:i+S+1]` | [data.py](cs336_basics/data.py) |
| 模型前向 | 词嵌入经过多个 Pre-Norm Transformer 块和最终 RMSNorm，再投影到词表 | [module.py](cs336_basics/module.py#L325) |
| 参数更新 | 计算交叉熵、反向传播、裁剪梯度，按线性预热和余弦衰减调整 AdamW 学习率 | [losses.py](cs336_basics/losses.py) · [optimizer.py](cs336_basics/optimizer.py) |
| 训练与恢复 | 按需读取磁盘上的 token，定期验证，保存模型、优化器状态和已完成步数 | [train.py](cs336_basics/train.py#L99) · [checkpoint.py](cs336_basics/checkpoint.py) |
| 自回归生成 | 从最后一个位置的分布采样，遇到文档结束符或达到生成上限时停止 | [generate.py](cs336_basics/generate.py#L7) |

读模型时可以从 [`Transformer_Block.forward()`](cs336_basics/module.py#L314) 开始。每个块包含因果多头自注意力和 SwiGLU 门控前馈网络。注意力在每个头的 Q 和 K 上应用旋转位置编码（RoPE）。两个子层都先做 RMSNorm，计算后再与各自的输入相加。

## 实验结果

### TinyStories 语言建模

训练环境为 Windows 11 和单张 RTX 5070 Ti。模型共有 **22,696,448** 个可训练参数，训练期间共处理 `32 × 256 × 40,000 = 327,680,000` 个 token 位置。训练窗口随机采样，可能重复覆盖同一段文本。

| 配置项 | 实验设置 |
| --- | --- |
| 数据 | 训练集 541,229,347 tokens，验证集 5,465,883 tokens，词表大小 10,000 |
| 模型 | 4 层，16 个注意力头，`d_model=512`，`d_ff=1344`，`rope_theta=10000` |
| 训练 | batch size 32，上下文长度 256，随机种子 42，梯度范数上限 1.0 |
| AdamW | `betas=(0.9, 0.999)`，`eps=1e-8`，权重衰减 0.01 |
| 学习率 | 预热 400 步至 `3e-4`，再按余弦曲线衰减至 `3e-5` |

下表摘自训练时的 W&B 日志。训练 loss 取自更新参数前的单个 batch。每 500 步更新后，[验证函数](cs336_basics/train.py#L17) 从验证集随机抽取 10 个 batch，计算每个 token 的平均交叉熵。

| 更新步数 | 训练 loss | 验证 loss |
| ---: | ---: | ---: |
| 500 | 2.9409 | 2.8737 |
| 5,000 | 1.7081 | 1.7495 |
| 10,000 | 1.5730 | 1.5937 |
| 20,000 | 1.4963 | 1.4881 |
| 30,000 | 1.4907 | 1.4317 |
| 40,000 | 1.4219 | **1.4148** |

### BPE 合并速度

早期实现每轮扫描全部候选字节对，优化后用最大堆选取频次最高的一对。在同一份 [TinyStories 样本](tests/fixtures/tinystories_sample_5M.txt) 上，两版输出的**词表完全相同，9,743 次合并的顺序也完全一致**。

| 实现 | 3 次耗时的中位数 | 相对速度 |
| --- | ---: | ---: |
| [全量扫描](https://github.com/Hex-Link/CS336-assignment1-basics/blob/a64617dc06349e445c30568ae0bb261a2051bfaf/cs336_basics/train_bpe.py) | 2.785 s | 1.0× |
| [最大堆与惰性删除](cs336_basics/train_bpe.py#L207) | 0.234 s | 11.9× |

环境为 Apple M5、Python 3.13.16，目标词表大小为 10,000。两版复用同一份预分词计数，只计时 `train_bpe_from_counts()`，包含状态初始化和合并。这个加速比只适用于本次小样本实验，完整 OpenWebText 的耗时需要单独测量。

<details>
<summary>复测两个版本的耗时和输出一致性</summary>

在保留 Git 历史的仓库根目录运行。命令将两个版本的源码读到临时目录，无需切换分支。

```bash
bench_dir="$(mktemp -d)"
git show a64617d:cs336_basics/train_bpe.py > "$bench_dir/scan.py"
git show e1bfe4f:cs336_basics/train_bpe.py > "$bench_dir/heap.py"
PYTHONPATH="$bench_dir" uv run python - <<'PY'
from statistics import median
from time import perf_counter
import scan, heap

special = ["<|endoftext|>"]
counts = heap.count_pretokens_parallel("tests/fixtures/tinystories_sample_5M.txt", special, 1)
times = {scan: [], heap: []}
for order in [(scan, heap), (heap, scan), (scan, heap)]:
    results = {}
    for impl in order:
        start = perf_counter()
        results[impl] = impl.train_bpe_from_counts(counts, 10000, special)
        times[impl].append(perf_counter() - start)
    assert results[scan] == results[heap]
for impl, values in times.items():
    print(impl.__name__, values, median(values))
print("speedup", median(times[scan]) / median(times[heap]))
PY
```

</details>

## 复现训练与生成

以下步骤从原始文本开始训练。完整语料、实验权重和 W&B 日志都[未纳入版本控制](.gitignore)。建议在新克隆的仓库根目录中操作，避免覆盖已有的 token 数组和 checkpoint。

### 1. 准备 TinyStories

新建 `data/` 目录，将 [TinyStories 训练集](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt) 和 [验证集](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt) 放进去，保留文件名 `TinyStoriesV2-GPT4-train.txt` 和 `TinyStoriesV2-GPT4-valid.txt`。仅训练集参与词表学习。

[分词器训练入口](cs336_basics/train_bpe.py#L356)的默认词表大小为 32,000，输出固定写入 `data/owt_vocab.pkl` 和 `data/owt_merges.pkl`。这里直接调用 `train_bpe()`，将词表大小设为 10,000，按[编码脚本](cs336_basics/prepare_tinystories.py#L169)需要的文件名保存，避免覆盖 OpenWebText 词表。

```bash
uv run python -c '
import pickle
from pathlib import Path
from cs336_basics.train_bpe import train_bpe

data = Path("data")
vocab, merges = train_bpe(
    data / "TinyStoriesV2-GPT4-train.txt", vocab_size=10000,
    special_tokens=["<|endoftext|>"], num_process=8,
)
for name, obj in [("vocab", vocab), ("merges", merges)]:
    with (data / f"TinyStoriesV2_{name}.pkl").open("xb") as f:
        pickle.dump(obj, f)
' &&
uv run python -m cs336_basics.prepare_tinystories
```

`xb` 模式会在目标文件已存在时报错。如果已有匹配的词表和合并规则，只运行最后一行。编码器按文档结束符分片，使用 8 个进程处理训练集、2 个进程处理验证集，按原文顺序拼回两个 `.npy` 文件。

### 2. 训练并保存 checkpoint

下面的命令使用上表的模型和优化配置。加上 `WANDB_MODE=disabled` 后，训练脚本仍会打印验证结果并保存权重，无需登录 W&B。需要记录曲线时可去掉这个环境变量。

```bash
WANDB_MODE=disabled uv run python -m cs336_basics.train \
  --train-data data/tinystories_train_tokens.npy \
  --val-data data/tinystories_valid_tokens.npy \
  --checkpoint checkpoints/tinystories_full.pt \
  --device cuda --seed 42 --vocab-size 10000 --context-length 256 \
  --d-model 512 --num-heads 16 --num-layers 4 --d-ff 1344 --rope-theta 10000 \
  --batch-size 32 --max-steps 40000 --warmup-steps 400 \
  --max-lr 3e-4 --min-lr 3e-5 --weight-decay 0.01 --max-grad-norm 1 \
  --eval-interval 500 --eval-batches 10 --save-interval 1000
```

脚本每 1,000 步及最后一步写入同一个 checkpoint。恢复训练时，在原命令中加入 `--resume checkpoints/tinystories_full.pt`，保持模型配置一致。`--max-steps` 表示目标总步数。checkpoint 包含模型、优化器和迭代步数，未保存随机数生成器状态，恢复后的采样序列可能变化。

### 3. 生成故事

[生成脚本](cs336_basics/generate.py#L65)读取的文件名前缀是 `TinyStory_`，编码脚本用的是 `TinyStoriesV2_`。首次生成前，按下面的命令复制训练所用的词表和合并规则，确保文件与 checkpoint 配套。

```bash
cp -i data/TinyStoriesV2_vocab.pkl data/TinyStory_vocab.pkl
cp -i data/TinyStoriesV2_merges.pkl data/TinyStory_merges.pkl
uv run python -m cs336_basics.generate
```

默认提示词为 `Once upon a time`，温度为 0.8，`top_p=0.9`。每一步使用最近至多 256 个 token 预测下一个 token，遇到 `<|endoftext|>` 或生成满 400 个 token 时停止。生成过程包含随机采样，输出可能与开头的节选不同。

## 分词器实现

<details>
<summary>字节级 BPE 训练、增量计数与最大堆</summary>

### BPE 训练实现记录

本仓库的 `cs336_basics/train_bpe.py` 实现了 byte-level BPE 训练流程。先统计 GPT-2 风格预分词单元的频次，再从 UTF-8 字节序列开始，反复合并语料中频次最高的相邻字节对。

#### 实现流程

1. **按特殊 token 切分文件块。** `find_chunk_boundaries()` 根据文件大小生成近似均匀的候选边界，再向后查找指定的特殊 token，使文本块尽量在文档分隔 token 处开始。读取和查找都按字节进行。
2. **预分词并统计词频。** `pre_tokenization()` 先按特殊 token 的正则模式拆开文本，再使用 `GPT2_PRETOKENIZATION_PATTERN` 切分普通文本。`count_pretokens_parallel()` 将各文本块交给进程池统计，再用 `Counter.update()` 合并各块结果。
3. **初始化字节级状态。** `initialize_bpe_state()` 将每个预分词编码为 UTF-8，再拆成单字节 token。其中，`word_tokens` 保存每个预分词当前的 token 序列。`pair_counts` 保存按语料词频加权的相邻 pair 总频次。`pair_to_word` 是反向索引，记录每个 pair 在哪些预分词中出现及其词内出现次数。
4. **选择并合并 pair。** `find_best_pair()` 选择频次最高的 pair。频次相同时，按 pair 的字节序取较大的 pair。`merge_pair_in_word()` 从左到右合并所有不重叠匹配。
5. **增量更新统计。** 每次合并后，只遍历含有该 pair 的预分词。`update_pair_stats()` 从旧 token 序列中移除旧 pair 统计，再将新序列产生的 pair 统计加入全局计数。当词表大小达到 `vocab_size` 或没有可合并的 pair 时，训练结束。

#### 用最大堆选择下一次合并

合并循环用最大堆维护候选 pair，避免每轮都扫描整个 `pair_counts` 查找最高频 pair。

- 初始化时把所有 pair 按当前频次加入堆。优先级按 `(频次, pair)` 降序排列，因此频次相同时仍选择字节序较大的 pair，保持原有 tie-break 规则。
- 每次 merge 后，只把受影响的词中旧序列和新序列涉及的 pair 记入 `changed_pairs`。本轮更新结束后，再按 `pair_counts` 的最新频次将这些 pair 入堆。
- 频次变化时先保留堆中的旧记录，取堆顶时对照 `pair_counts`，跳过已经过期的记录。这种做法称为惰性删除。
- 当堆积累的记录明显多于有效 pair 时，从当前 `pair_counts` 重建堆，限制堆空间增长。

因此，候选 pair 的选择从每轮全量扫描改为堆顶读取，更新工作集中在本轮受影响的 pair 上。合并及计数更新仍按原流程执行。

[当前实现](cs336_basics/train_bpe.py#L207)在 `len(pair_heap) > 4 * len(pair_counts) + 1024` 时重建堆。

#### 训练入口与结果

[`__main__` 入口](cs336_basics/train_bpe.py#L356)默认读取 `data/TinyStoriesV2-GPT4-train.txt`，使用 `vocab_size=32000`、特殊 token `<|endoftext|>` 和 `num_process=8`。运行前请确认 `input_path` 指向本机实际数据文件。命令行可用 `--input-path` 指定路径，复现 TinyStories 配置时应显式传入 `--vocab-size 10000`。

命令行的 `--stage all` 会依次完成计数和合并，也可先用 `--stage pretokenize` 保存词频，再用 `--stage merge` 加载同一份 `--word-counts-path`。这样修改词表大小时就能复用统计结果。

`train_bpe()` 返回词表和有序合并规则。

- `vocab` 的类型为 `dict[int, bytes]`，将 token ID 映射到字节串。初始词表由特殊 token 和全部 256 种单字节 token 组成。
- `merges` 的类型为 `list[tuple[bytes, bytes]]`，按训练顺序记录每一步被合并的左右字节 token。

</details>

<details>
<summary>Tokenizer 编码、解码与文件加载</summary>

### Tokenizer 编码与解码实现记录

`cs336_basics/tokenizer.py` 使用训练得到的 `vocab` 和 `merges` 将文本编码为 token ID，并支持从 token ID 还原文本。实现按特殊 token、GPT-2 预分词、byte-level BPE 和 ID 映射分段处理。

#### 编码与解码流程

1. **初始化查表。** `Tokenizer.__init__()` 保存 `vocab`、`merges` 和 `special_tokens`，建立 `token2id`（字节串到 ID）以及 `merge2rank`（相邻字节 token 对到合并顺序）的查表。若传入的特殊 token 尚未出现在词表中，则将其 UTF-8 字节串追加到词表。
2. **优先识别特殊 token。** `encode()` 使用按长度从长到短排列、并经过 `re.escape()` 转义的正则表达式切分文本。正则的捕获组会把匹配到的特殊 token 保留在分段结果中。特殊 token 直接查表，不进入普通 BPE 流程。
3. **普通文本预分词。** `_encode_text_segment()` 使用 `GPT2_PRETOKENIZATION_PATTERN` 将普通文本切成 pre-token，再逐个调用 `_encode_token()`。
4. **应用 BPE merges。** `_encode_token()` 将一个 pre-token 编码为 UTF-8 字节并拆为单字节 token。每轮从当前相邻 pair 中选择 rank 最小的 pair，从左向右合并其不重叠出现。没有可合并 pair 后，再将最终字节 token 映射为 ID。
5. **解码。** `decode()` 根据 ID 找回词表中的字节串，按顺序拼接后统一执行 UTF-8 解码，并用 `errors="replace"` 替换不合法的 UTF-8 序列。
6. **流式编码。** `encode_iterable()` 每次读取 iterable 提供的一段文本，调用 `encode()` 并通过 `yield from` 逐个产出 ID，不需要一次性读入整个文件。

#### 文件加载与测试记录

作业要求的 [`Tokenizer.from_files()`](cs336_basics/tokenizer.py#L56) 已实现。它用 `pickle.load()` 读取序列化的 `vocab` 和 `merges`，两份文件须与训练端的保存格式一致。[测试适配器 `get_tokenizer()`](tests/adapters.py#L644) 直接构造 `Tokenizer(vocab, merges, special_tokens)`，因此这组测试不覆盖文件加载方法。上面的编码与生成命令都会调用 `from_files()`。

</details>

## 测试情况

```bash
uv run pytest -q -rs
```

在 macOS、Python 3.13.16、PyTorch 2.11.0 上运行 [`e1bfe4f`](https://github.com/Hex-Link/CS336-assignment1-basics/commit/e1bfe4f91d3d58255dc8fda42a5e9ac8d515d191) 的代码，结果为 **45 项通过、1 项失败、2 项跳过**。首次运行分词器对照测试时，`tiktoken` 可能需要联网获取 GPT-2 词表。

- [`test_silu_matches_pytorch`](tests/test_model.py#L193) 在 [`run_silu()`](tests/adapters.py#L466) 处遇到 `NotImplementedError`。直接用同一组输入比较 [`SiLU()`](cs336_basics/module.py#L117) 和 PyTorch 的 `F.silu()`，最大绝对误差约为 `5.96e-8`。测试适配器仍待接入。
- 单独运行 `uv run pytest tests/test_train_bpe.py tests/test_tokenizer.py -q -rs`，26 项通过、2 项跳过。German、TinyStories、特殊 token 换行和 iterable 编码用例均为 `PASSED`。[两项内存限制测试](tests/test_tokenizer.py#L416) 仅在 Linux 上运行，在 macOS 上标为 `SKIPPED`，内存行为仍需在 Linux 上验证。
- 此前在 Windows PC 上运行 `uv run pytest tests/test_train_bpe.py`，3 项测试通过。该次验证未记录完整 OpenWebText（OWT）32K 合并的总耗时。
