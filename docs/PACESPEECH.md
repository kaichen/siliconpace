# PaceSpeech

PaceSpeech 在 Apple Silicon 上运行 [Ming-3.0-tts-0.5B Dense](https://github.com/inclusionAI/Ming-3.0-tts)。它使用 [MLX Audio](https://github.com/Blaizzy/mlx-audio) 的 Ming 模型，提供本地量化、长文本分段和自适应批处理。推荐从默认 Q8 开始。

## 首次准备

需要 arm64 macOS、Xcode 工具链、CMake 3.22+、Python 3、`curl` 和 `uv`。从仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pacespeech
build/pacespeech prepare
```

构建生成启动器和共享采样库 `libsiliconpace_pace.dylib`。首次 `prepare` 使用 [uv.lock](../apps/pacespeech/uv.lock) 安装独立的 Python 3.12 环境，然后通过 [hf-mirror 上的固定版本](https://hf-mirror.com/inclusionAI/Ming-3.0-tts-0.5B/tree/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9) 获取模型。程序逐个校验 [10 个文件的 SHA-256](../scripts/fetch_ming_tts.py)，校验通过才发布文件。遇到同名但校验失败的文件会停止并保留原件。

| 位置 | 内容 |
| --- | --- |
| `models/ming-3.0-tts-0.5b/` | 原始权重、配置、分词器和 MIT 许可证，合计约 3.00 GB |
| `apps/pacespeech/.venv/` | 独立的 Python 运行环境 |
| `~/.cache/siliconpace/pacespeech/` | 按精度缓存的 MLX 权重和批处理统计 |

`prepare --verify-only` 可离线重验全部源文件。两个命令都接受 `--model` 和 `--cache-dir`。切换精度时，首次合成会从本地原件生成所需缓存，也可提前执行 `build/pacespeech prepare --precision q4`。保留原始目录，后续启动仍需读取配置、分词器并核对源文件标识。缓存写入使用文件锁和原子替换，命中时直接加载已打包的权重。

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

合成完成后，`speech.wav` 为 44.1 kHz 单声道 16 位 PCM。`run.json` 包含原文、音色、朗读指令、精度、缓存命中状态、分批明细、限幅前超界样本数和 MLX 峰值内存。分享运行记录前请检查文本隐私。`generation_s` 从生成首批开始计时，`rtf` 是生成秒数除以音频秒数，越小越快。`total_s` 包含模型加载，未计入启动器与 Python 进程启动时间。

## 权重与调度

| `--precision` | 参与合成的权重 | 量化方式 |
| --- | ---: | --- |
| `bf16` | 2,120,386,216 B | 保留原始精度，作为对照 |
| `q8` | 1,133,091,496 B | 433 个线性层或嵌入矩阵使用 Q8 |
| `q4` | 834,902,696 B | 280 个矩阵使用 Q4，153 个矩阵使用 Q8 |

三种模式都跳过仅供参考录音使用的 348 个编码器张量。量化使用 MLX 原生 affine 格式，每组 64 个权重。关键输入输出投影、停止判断和波形输出头保留浮点精度。

混合 Q4 保留文本主干首尾各两层、文本嵌入和扩散模块的 Q8 精度。首次打包时，对音频解码器每个候选矩阵均匀抽取至多 128 行，计算 Q4 重建均方误差。在形状和用途相同的矩阵中，误差最大的四个保留 Q8。后续从打包后的矩阵宽度恢复分配方案。`weights.vae_q8_layers` 记录选中的层号。

CPU 根据文本长度、每批耗时和可用的 GPU 功耗数据选择并发度。调度器在正常合成中学习，以每秒合成的语音量除以 GPU 功率的平方根作为比较指标。设备、精度、量化布局、扩散步数、编译设置和 `--pace` 区分缓存。首次从单段或双段开始，根据实际收益尝试四段并发。长度差异大时可单独处理。无需预跑 benchmark。

合成支持 `--pace eco|balanced|max`。默认 `balanced`，触发退让时自动批次降到单段。`eco` 常态最多两段，压力下单段。`max` 保留自动选择的并发度，严重热压力下仍退让。手动指定 `--batch-size` 会保留批次设置。所有模式在语音特征生成的同步点检查[共享预算](ARCHITECTURE.md#退让与恢复)，调度器跳过压力期间的批次学习。

`run.json` 中 `pace` 汇总实际采样和等待时间。`gpu_joules_estimate` 使用整机 GPU 平均功率与生成时长估计，采样不足时为 `null`。

每段独立处理提示词，生成阶段合并 KV 缓存，各段使用独立的随机序列，完成的行立即退出批次。程序按原顺序解码并写入 WAV。达到上下文上限仍未正常停止时，会拆分相应片段重试。空音频、静音片段或非有限采样会中止合成并清理临时输出。

## 如何复测

以下对照使用相同原文、灵小柔、种子 42 和 10 步扩散。在 Apple M2 Max、MLX 0.32.5、MLX Audio 0.6.12 上预先生成权重缓存，使用曾处理过该模型的调度统计，四种配置交错运行各三次，中间没有等待冷却。每次启动独立 CLI 进程。表中为中位数，整条命令时间由外部计时器记录。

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

`mx.compile` 编译每个扩散步骤重复执行的 DiT 前向计算，保留原采样器的随机数、CFG 和 Euler 更新。在上述机器上，用三个真实声学片段各自的条件和噪声回放 10 步扩散，预热后测 24 次。每个片段的 Q8 中位耗时从 19.29 ms 降到 15.91 ms，编译前后的输出逐值一致。相同输入下，Core ML 的 `CPU_AND_NE` 配置使用 W8 时为 22.14 ms，FP16 时为 37.35 ms。当前发布路径使用 MLX Metal。

## 限制

- 支持内置音色和自由指令。当前未启用参考录音克隆。
- 回读能发现漏词和重复，不能衡量音色、韵律或主观听感。批大小和量化精度可改变采样轨迹，即使种子相同也可能生成不同的波形。
- GPU 能耗来自系统级计数器，包含同时使用 GPU 的其他任务。计数器不可用时，调度器仍可使用耗时反馈。Core ML 对照只测扩散子模块，无法据此确认每个算子都在 ANE 上执行。
