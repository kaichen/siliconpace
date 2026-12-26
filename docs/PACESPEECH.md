# PaceSpeech

PaceSpeech 在 Apple Silicon 上运行 [Ming-3.0-tts-0.5B Dense](https://github.com/inclusionAI/Ming-3.0-tts)。它使用 [MLX Audio](https://github.com/Blaizzy/mlx-audio) 的 Ming 模型，提供本地量化、长文本分段和自适应批处理。推荐从默认 Q8 开始。

## 首次准备

需要 arm64 macOS、Xcode 工具链、CMake 3.22+、Python 3、`curl` 和 `uv`。从仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pacespeech
build/pacespeech prepare --prequantized --precision q8
```

构建生成启动器和共享采样库 `libsiliconpace_pace.dylib`。首次 `prepare` 使用 [uv.lock](../apps/pacespeech/uv.lock) 安装独立的 Python 3.12 环境。`--prequantized` 通过 hf-mirror 下载 [PaceSpeech 的预量化包](https://huggingface.co/k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech)，无需 BF16 原件或本地量化。程序按固定版本[逐项校验 SHA-256](../scripts/fetch_ming_tts.py)，遇到同名文件校验失败时停止并保留原件。

```sh
# 如需混合 Q4，准备和合成时均指定 q4。
build/pacespeech prepare --prequantized --precision q4
build/pacespeech prepare --prequantized --precision q4 --verify-only
```

也可以直接执行 `hf download k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech --include 'q8/*' --local-dir models/ming-3.0-tts-0.5b`。用 `--model` 指定其他下载目录时，传入包含 `q8/` 或 `q4/` 的父目录。`synthesize` 和 `worker` 优先加载对应子目录，也能直接读取单个精度目录。

| 位置 | 内容 |
| --- | --- |
| `models/ming-3.0-tts-0.5b/q8/` 或 `q4/` | 含配置、分词器和 MIT 许可证的预量化包，分别约 1.15 GB 和 0.85 GB |
| `models/ming-3.0-tts-0.5b/` | 可选的原始权重及配套文件，合计约 3.00 GB |
| `apps/pacespeech/.venv/` | 独立的 Python 运行环境 |
| `~/.cache/siliconpace/pacespeech/` | 按精度缓存的 MLX 权重和批处理统计 |

如需 BF16 或自行量化，执行 `build/pacespeech prepare` 下载 [上游固定版本](https://hf-mirror.com/inclusionAI/Ming-3.0-tts-0.5B/tree/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9) 并生成本机 Q8 缓存。此路径需保留原件以核对缓存标识。`prepare --verify-only` 离线重验原件。三个子命令都接受 `--model` 和 `--cache-dir`。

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
- 默认 `--seed 42 --steps 10 --batch-size auto`。固定批大小可选 `1`、`2`、`4`，尾批按剩余片段数缩小。基准对照可用 `--batch-size 1 --no-fast-flow --precision bf16`。

合成完成后，`speech.wav` 为 44.1 kHz 单声道 16 位 PCM。`run.json` 包含原文、音色、朗读指令、精度、缓存命中状态、分批明细、限幅前超界样本数和 MLX 峰值内存。分享运行记录前请检查文本隐私。`generation_s` 从生成首批开始计时，`rtf` 是生成秒数除以音频秒数，越小越快。单次合成的 `total_s` 包含模型加载，未计入启动器与 Python 进程启动时间。

## 常驻 Worker

用 `worker` 连续处理请求。它从标准输入逐行读取 JSON，通过标准输出逐行返回 JSON。进程按输入顺序执行，读到 EOF 后退出。以下示例在同一进程中合成两条语音。

```sh
build/pacespeech worker --precision q8 --pace balanced <<'JSONL'
{"id":"zh","text":"早上好，今天去公园吧。","language":"zh","output_dir":"runs/worker-zh"}
{"id":"en","text":"See you tomorrow.","language":"en","voice":"US_Emma","output_dir":"runs/worker-en"}
JSONL
```

- 首行 `status=ready` 返回 `precision`、`compiled_flow` 和 `load_s`。模型只加载一次。第一次遇到新的活跃批宽时仍会编译对应图。
- 每个请求必须提供非空的 `text` 和新目录 `output_dir`。可选 `id` 取字符串或整数。路径相对进程的工作目录解析，已有目录不会被覆盖。
- 可覆盖 `language`、`voice` 或 `instruct`、`seed`、`steps`、`pace` 和 `batch_size`。音色与朗读指令互斥。后续请求使用启动时的默认值。模型、精度、缓存目录和 `--no-fast-flow` 由启动参数决定。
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

三种模式都跳过仅供参考录音使用的 348 个编码器张量。量化使用 MLX 原生 affine 格式，每组 64 个权重。关键输入输出投影、停止判断和波形输出头保留浮点精度。

混合 Q4 保留文本主干首尾各两层、文本嵌入和扩散模块的 Q8 精度。首次打包时，对音频解码器每个候选矩阵均匀抽取至多 128 行，计算 Q4 重建均方误差。在形状和用途相同的矩阵中，误差最大的四个保留 Q8。后续从打包后的矩阵宽度恢复分配方案。`weights.vae_q8_layers` 记录选中的层号。

CPU 根据文本长度、每批耗时和可用的 GPU 功耗数据选择并发度。调度器在正常合成中学习，以每秒合成的语音量除以 GPU 功率的平方根作为比较指标。设备、精度、量化布局、扩散步数、编译设置和 `--pace` 区分缓存。首次从单段或双段开始，根据实际收益尝试四段并发。长度差异大时可单独处理。无需预跑 benchmark。

合成支持 `--pace eco|balanced|max`。默认 `balanced`，触发退让时自动批次降到单段。`eco` 常态最多两段，压力下单段。`max` 保留自动选择的并发度，严重热压力下仍退让。手动指定 `--batch-size` 会保留批次设置。所有模式在生成每个声学片段后检查[共享预算](ARCHITECTURE.md#退让与恢复)，调度器跳过压力期间的批次学习。

`run.json` 中 `pace` 汇总实际采样和等待时间。`gpu_joules_estimate` 使用整机 GPU 平均功率与生成时长估计，采样不足时为 `null`。

每段独立处理提示词，生成阶段合并 KV 缓存，各段使用独立的随机序列，完成的行立即退出批次。前四步不能提前结束，批处理从第五步开始读取停止标志。`balanced` 和 `eco` 合并提交停止判断和扩散计算，`max` 在预算充足时提前提交判断，让 CPU 在 GPU 计算本步时准备下一步。程序按原顺序写入 WAV。达到上下文上限仍未正常停止时，会拆分相应片段重试。空音频、静音片段或非有限采样会中止合成并清理临时输出。

## 如何复测

以下是引入整段扩散编译与 GPU 波形重建前的对照，使用相同原文、灵小柔、种子 42 和 10 步扩散。在 Apple M2 Max、MLX 0.32.5、MLX Audio 0.6.12 上预先生成权重缓存，使用曾处理过该模型的调度统计，四种配置交错运行各三次，中间没有等待冷却。每次启动独立 CLI 进程。表中为中位数，整条命令时间由外部计时器记录。

| 配置 | 音频长度 | 生成耗时 | 整条命令 | RTF | GPU 估算能耗 / 音频秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16，单段，关闭编译 | 13.86 s | 6.55 s | 7.73 s | 0.473 | 6.52 J |
| Q8，单段 | 13.58 s | 3.83 s | 4.99 s | 0.282 | 3.55 J |
| Q8，自适应 | 13.58 s | 1.89 s | 3.05 s | 0.139 | 2.70 J |
| 混合 Q4，自适应 | 13.30 s | 1.87 s | 3.01 s | 0.140 | 2.73 J |

```sh
text='雨停以后，街边的小店陆续打开了门。沿着河岸慢慢走，就能看见一座石桥。桥的对面有家书店，窗台上摆着几盆绿植。推门进去，你会闻到咖啡和新书的味道。'
time build/pacespeech synthesize --text "$text" -l zh --voice 灵小柔 \
  --precision q8 --batch-size auto --seed 42 --steps 10 --output-dir runs/ming-check

# 可选。需要 PaceTranscribe Full Q8_0、本地权重和 FFmpeg。
build/pacetranscribe transcribe --model models/cohere-transcribe-2-q8_0.gguf \
  --input runs/ming-check/speech.wav -l zh --transcript-mode verbatim \
  --profile compact --no-ane --output-dir runs/ming-check-asr
```

12 次长句输出全部通过 PaceTranscribe 回读，每次与原文的 63 个汉字一致。另测 4 段中文和 1 段英文，覆盖两个中文音色、英文音色和自由指令。按 Unicode NFKC 规范化、忽略大小写、标点和空白后，BF16 和 Q8 各 5/5 匹配。混合 Q4 中文 4/4 匹配，英文回读将 `seven` 写成 `7`。这 27 份 WAV 均无削波。

额外用 Q8 合成一段 186 字中文和日、韩、德、法、西各一条短句，6 次回读均匹配。中文段落拆成 12 段，分三批生成，共 39.74 秒音频，生成耗时 5.84 秒。

另用 5 组相同的 Q4 声学隐变量，分别交给 BF16、固定分配和动态分配的解码器。对照 BF16，动态分配将平均波形相对均方根误差从 10.70% 降到 8.40%，多窗口频谱幅值相对误差从 5.26% 降到 4.60%。两种混合精度解码器的权重均为 237,697,572 字节。

## 后端选择

默认 10 步推理把整段 Euler 积分编译成一张 MLX 图。按活跃行数缓存时间嵌入，每个声学片段只投影一次条件和历史。DiT 和 Aggregator 将前面各层的 Q、K、V 权重按输出行拼接，当注意力头为 64 维 BF16、序列长度为 2 或 3 时，用一个 SIMD 组完成每个查询的交错旋转位置编码、分数归约和 Softmax。其余形状使用 `mx.fast.rope` 和 MLX 注意力。末层只计算所需位置的查询和前馈网络，保留全部键、值和原始位置。Aggregator 单独编译，原采样器负责噪声和随机序列。非默认步数使用原投影和逐步编译的 DiT。`--no-fast-flow` 关闭扩散与 Aggregator 编译。使用 `worker --pace max` 并固定 `--batch-size` 时，Worker 在就绪前用零张量预编译该批宽的 10 步图，保留请求的随机种子。首次遇到其他活跃行数时按需编译。

AudioVAE 分别上采样各段，再按长度补齐。填充不超过总位置数的 25% 时，24 层主干合并处理，掩码保留因果关系与滑动窗口。超出时逐段处理。波形重建前裁去补齐的频谱帧。GPU 合并频谱帧执行 `mx.fft.irfft`，再由 Metal 对各段独立做重叠相加。每个样本使用实际参与叠加的窗函数平方和归一化，保留首尾边界。CPU 使用 MLX Audio 原始解码路径。`--no-fast-flow` 不切换波形重建后端。

### 四句合成与常驻延迟

在同一台 M2 Max 上，使用上文四句话，固定 Q8、每批 4 段、种子 42 和 10 步扩散。对照版本为 `d495648`。各档位分别交错启动新旧 Python CLI 各三次，同轮启动一个 Worker 并发送六次请求。首条只计一次，其他各列为中位数。独立进程从启动 Python 计到退出，包含导入、加载与写盘。Worker 首条从启动计到第一条完整响应，后五条从发送计到响应。均使用本地权重缓存。

| 档位 | 原版独立进程 | 新版独立进程 | Worker 首条 | Worker 后五条 | 后五条生成 RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| `balanced` | 3.316 s | 3.008 s | 2.754 s | 1.669 s | 0.121 |
| `max` | 3.109 s | 2.777 s | 2.572 s | 1.624 s | 0.118 |

`balanced` 独立进程的生成时间从 1.943 s 降至 1.662 s，音频从 13.58 s 变为 13.80 s，MLX 峰值内存从 1.39 GB 增至 1.74 GB。常驻复用主要省去重复启动和加载。在这组输入上，新版 Worker 与新版独立进程的 WAV 逐字节相同。

用固定的 Full Q8_0 转录器回读 BF16、Q8 和混合 Q4 共 33 份 WAV，规范化后 32 份匹配原文，混合 Q4 的英文仍将 `seven` 写成 `7`。33 份均无削波。另固定同一组隐变量，比较批量和逐行 AudioVAE 的 89 个片段，长度全部一致。40 个波形发生变化的片段中，最低 Log-Mel SNR 为 43.23 dB。频谱采用 FP64、2048 点周期 Hann 窗、441 点帧移、80 个 Slaney 频带和基于参考峰值的 −80 dB 下限，不做时间对齐。此指标只度量波形重建误差。

### 历史对照

以下数据记录整图编译与 GPU 逆变换首次落地时的表现，早于批量 AudioVAE 和常驻 Worker。

在同一台 M2 Max 上回放四段 Q8 隐变量，长度分别为 24、30、31、24 个声学片段。八次计时的 AudioVAE 和波形重建中位数从 90.32 ms 降到 62.60 ms。这项测量不计入文本处理、扩散、模型加载和进程启动。

对照 [11b0065](https://github.com/kaichen/siliconpace/commit/11b00657ca29d0e59d02c14fdcebb657e05f2357)，固定相同文本、种子、精度和实际批宽，重跑前述七种语言的 33 次合成。声学隐变量、分段长度和全部 ASR 回读均与基线一致，未出现削波。量化到 PCM 前，浮点波形的相对 L2 误差最高为 1.103 × 10⁻⁶。写入 16 位 PCM 后，约 0.14% 的样本相差一个最低有效位。

同一段 63 字中文做独立进程交错对照，Q8 单段模式的生成中位数从 3.90 s 降至 3.62 s。Q8 四段并发时，`balanced` 两版均约 1.98 s，`max` 从 2.00 s 降至 1.86 s。后者的 GPU 估算能耗从 38.8 J 升至 45.3 J，因此只在 `max` 提前提交停止判断。

最初选择后端时，用三个真实声学片段回放 10 步扩散，预热后测 24 次。Q8 单步图编译前后的中位耗时分别为 19.29 ms 和 15.91 ms。同样的输入在 Core ML `CPU_AND_NE` 配置下，W8 为 22.14 ms，FP16 为 37.35 ms。

## 限制

- 支持内置音色和自由指令。当前未启用参考录音克隆。
- 回读能发现漏词和重复，不能衡量音色、韵律或主观听感。批大小和量化精度可改变采样轨迹，即使种子相同也可能生成不同的波形。
- GPU 能耗来自系统级计数器，包含同时使用 GPU 的其他任务。计数器不可用时，调度器仍可使用耗时反馈。Core ML 对照只测扩散子模块，无法据此确认每个算子都在 ANE 上执行。
