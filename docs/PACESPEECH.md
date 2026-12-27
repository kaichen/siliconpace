# PaceSpeech

PaceSpeech 在 Apple Silicon 上用 C++ 和 Metal 运行 [Ming-3.0-tts-0.5B Dense](https://github.com/inclusionAI/Ming-3.0-tts)。分词、生成、波形重建和常驻 Worker 都在本机执行。应用和命令行直接读取已发布的权重，可离线推理。

## 首次准备

使用 [Mac 应用](MACOS.md) 时，在「语音合成」点击「准备模型」即可。构建原生命令行需要 arm64 macOS、Xcode、CMake 3.22+ 和构建用 Python 3.10+。在仓库根目录运行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pacespeech
build/pacespeech prepare --precision q8
build/pacespeech check --precision q8
```

构建不会下载模型。`prepare` 通过 HF Mirror 下载 [固定版本的 Q8 或混合 Q4](https://huggingface.co/k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech)，在本机校验 SHA-256，最后发布权重文件。`prepare --verify-only` 离线逐文件校验，`check` 在不启动 GPU 的情况下检查分词器和张量形状。`--prequantized` 仍可使用。

```sh
# 如需混合 Q4，准备和合成时均指定 q4。
build/pacespeech prepare --precision q4
build/pacespeech prepare --precision q4 --verify-only
```

也可以直接执行 `hf download k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech --include 'q8/*' --local-dir models/ming-3.0-tts-0.5b`。用 `--model` 指定其他下载目录时，传入包含 `q8/` 或 `q4/` 的父目录。`synthesize` 和 `worker` 优先加载对应子目录，也能直接读取单个精度目录。

| 位置 | 内容 |
| --- | --- |
| `models/ming-3.0-tts-0.5b/q8/` 或 `q4/` | 含配置、分词器和 MIT 许可证的预量化包，分别约 1.15 GB 和 0.85 GB |
| `models/ming-3.0-tts-0.5b/` | 可选的原始权重及配套文件，合计约 3.00 GB |
| `~/.cache/siliconpace/pacespeech/` | 批处理统计和已有的量化缓存 |

如需 [BF16 原件](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B)，运行 `build/pacespeech prepare --precision bf16`。已有上游原件和本机转换缓存的用户可直接选择相同精度，程序只复用与发布清单 SHA-256 一致的量化文件。`synthesize`、`worker` 和 `check` 都不会联网下载。

## 合成

每次指定一个新输出目录。下例依次演示中文音色、英文标准输入和带朗读指令的文本文件。

```sh
build/pacespeech synthesize -l zh --voice 灵小柔 \
  --text '早上好，今天的阳光很好，我们一起去公园散步吧。' \
  --output-dir runs/ming-zh

printf '%s\n' 'The morning train leaves at seven. Please wait by the blue door.' | \
  build/pacespeech synthesize --input - -l en --voice US_Emma \
  --output-dir runs/ming-en

build/pacespeech synthesize --input story.txt -l zh --precision q4 \
  --instruct '请用轻柔、自然的语气朗读，像是在提醒一位老朋友。' \
  --output-dir runs/ming-story
```

- `--input` 接受 UTF-8 文本文件或 `-`，与 `--text` 二选一。
- `--voice` 使用[官方音色标识](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instruction_en.md#built-in-premium-voices)，如 `灵楷`、`灵信远_高兴`、`UK_George`。自由朗读指令用 `--instruct`。两者互斥。
- `-l` 支持 `auto zh en ja ko de es fr`。中文或自动模式下含汉字的文本默认用灵小柔，其他情况默认用 US_Emma。日语、韩语、德语、西班牙语和法语请显式指定语言。
- 默认 `--seed 42 --steps 10 --batch-size auto`。固定批大小可选 `1`、`2`、`4`，尾批按剩余片段数缩小。固定精度、种子和批大小便于比较。

合成后，`speech.wav` 为 44.1 kHz 单声道 16 位 PCM。`run.json` 包含原文、音色、朗读指令、精度、权重文件大小、各批耗时、削波计数和 Metal 分配量峰值。分享记录前请检查文本隐私。`generation_s` 从首批生成开始计时。`gpu_s` 汇总本进程命令缓冲区的 GPU 时间。`rtf` 为生成秒数除以音频秒数。单次合成的 `total_s` 包含模型加载。

## 常驻 Worker

用 `worker` 连续处理请求。它从标准输入逐行读取 JSON，通过标准输出逐行返回 JSON。进程按输入顺序执行，读到 EOF 后退出。以下示例在同一进程中合成两条语音。

```sh
build/pacespeech worker --precision q8 --pace balanced <<'JSONL'
{"id":"zh","text":"早上好，今天去公园吧。","language":"zh","output_dir":"runs/worker-zh"}
{"id":"en","text":"See you tomorrow.","language":"en","voice":"US_Emma","output_dir":"runs/worker-en"}
JSONL
```

- 首行 `status=ready` 返回 `precision`、`compiled_flow` 和 `load_s`。原生管线使用预先创建的专用 Metal 算子，`compiled_flow` 始终为 `false`。Worker 复用只读权重映射、时间嵌入和工作缓冲区。
- 每个请求必须提供非空的 `text` 和新目录 `output_dir`。可选 `id` 取字符串或整数。路径相对进程的工作目录解析，已有目录不会被覆盖。
- 可逐条覆盖 `language`、`voice` 或 `instruct`、`seed`、`steps`、`pace` 和 `batch_size`。音色与朗读指令互斥。模型、精度和缓存目录由启动参数决定。
- `status=complete` 原样返回 `id`，附带 `output_dir`、`audio_s`、`generation_s` 和 `total_s`。每次请求的 `run.json` 中 `load_s` 为 0，`total_s` 从处理该请求开始计时。测首条延迟时还要计入进程启动至 `ready` 的时间。
- `status=error` 返回 `id` 和 `error`，无法解析请求时 `id` 为 `null`。Worker 继续处理下一行。每条请求使用独立的随机种子、生成缓存和采样基线。
- 可选 `"stream":true`。在终态前，Worker 按句子顺序发送若干条 `status=audio`，每条包含 `id`、`sample_rate` 和 Base64 编码的 `pcm`。分别解码各条消息，再按顺序拼接 44.1 kHz、单声道、16 位小端 PCM，可得到本次 `speech.wav` 的全部采样。只在收到 `complete` 后将音频视为完整结果。
- 流式模式在首句生成过程中提前重建波形，保留最后 80 ms 供插值和逆变换使用。它沿用相同的分句、种子和扩散步数。由于前缀与整批的浮点计算形状不同，流式和非流式采样值可能有细小差异。流式耗时不参与普通批量调度的学习。

## 权重与调度

| `--precision` | 参与合成的权重 | 量化方式 |
| --- | ---: | --- |
| `bf16` | 2,120,386,216 B | 保留原始精度，作为对照 |
| `q8` | 1,133,091,496 B | 433 个线性层或嵌入矩阵使用 Q8 |
| `q4` | 834,902,696 B | 280 个矩阵使用 Q4，153 个矩阵使用 Q8 |

三种模式都跳过仅供参考录音使用的 348 个编码器张量。Q4、Q8 直接读取每组 64 个值的 affine 量化矩阵。文件内未对齐的量化矩阵通过字节偏移读取，无需展开整套权重。关键输入输出映射、归一化和预测头保留 BF16。

混合 Q4 保留文本主干首尾各两层、文本嵌入和扩散模块的 Q8 精度。音频解码器按矩阵用途和形状分组，采样重建误差较大的四个矩阵保留 Q8。运行时依据每行实际打包宽度选择专用 kernel。

CPU 根据文本长度、每批耗时和可用的 GPU 功耗数据选择并发度。调度器在正常合成中学习，以每秒合成的语音量除以 GPU 功率的平方根作为比较指标。设备、精度、权重字节数、扩散步数和 `--pace` 区分统计。无需预跑 benchmark。

合成支持 `--pace eco|balanced|max`。默认 `balanced`，触发退让时自动批次降到单段。`eco` 常态最多两段，压力下单段。`max` 保留自动选择的并发度，严重热压力下仍退让。手动指定 `--batch-size` 会保留批次设置。所有模式在生成每个声学片段后检查[共享预算](ARCHITECTURE.md#退让与恢复)，调度器跳过压力期间的批次学习。

`run.json` 中 `pace` 汇总实际采样和等待时间。`gpu_joules_estimate` 使用整机 GPU 平均功率与生成时长估计，采样不足时为 `null`。

每段拥有独立的 KV 区间和随机序列。生成从第五步开始检查停止标志，已完成的行退出活跃批次。程序按原顺序写入 WAV。未输出流式前缀的片段达到上下文上限时可拆分重试。空音频、静音或非有限采样会中止合成并清理临时输出。

## 推理和复测

[原生引擎](../src/speech/model.mm) 执行 Qwen2 文本主干、8 层扩散 Transformer、8 层聚合器和 24 层 AudioVAE。短序列注意力在一个 SIMD 组中计算交错 RoPE 和 Softmax。AudioVAE 先按各片段真实长度插值，再打包执行 64 帧滑窗注意力。Accelerate 完成 3528 点逆变换与重叠相加。

在已准备 Q8 的机器上运行以下命令，检查独立请求、错误恢复和流式 PCM 与同次保存的 WAV 是否一致。

```sh
python3 -B tests/test_speech_native.py build/pacespeech models/ming-3.0-tts-0.5b q8
```

开发时可选用 [Ming 数值对照工具](../tools/ming_reference/README.md) 复查量化方案、固定隐变量和回读质量。

## 限制

- 支持内置音色和自由指令。当前未启用参考录音克隆。
- 回读能发现漏词和重复，无法衡量音色、韵律或主观听感。量化、批大小和浮点计算顺序可改变采样轨迹，即使种子相同也可能生成不同的波形。
- GPU 能耗来自系统级计数器，包含其他进程的 GPU 活动。计数器不可用时，调度器仍可使用耗时反馈。
