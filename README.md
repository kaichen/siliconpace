# SiliconPace

SiliconPace 在 Apple Silicon Mac 上本地处理语音。可在原生 Mac 应用里完成转录和合成，也可单独使用命令行或 HTTP 接口。

- [SiliconPace for Mac](#siliconpace-for-mac) 支持拖放文件和文字、管理模型与本地服务、切换资源档位。
- [PaceTranscribe](#pacetranscribe) 使用 Cohere Transcribe 2 将录音转为文字。
- [PaceSpeech](#pacespeech) 使用 Ming-3.0-tts-0.5B Dense 将文字合成为语音。
- [PaceAPI](#paceapi) 在一台 Mac 上提供两款应用共用的网页和 HTTP 接口。

两款应用都支持 `--pace eco|balanced|max`。默认 `balanced` 在前台应用繁忙或检测到内存带宽争用时，让出一部分 GPU 和 CPU 时间。`eco` 平时也留出余量，`max` 优先当前任务。三档都会响应严重热压力。查看 `run.json` 中的 `pace` 了解退让原因和实际采样。详见[架构与预算策略](docs/ARCHITECTURE.md)。

## SiliconPace for Mac

在 Apple Silicon Mac 上准备 Xcode、CMake 3.22+、Python 3.10+、`uv`、Node.js 22+、npm 和支持 `fd:` 的 FFmpeg。在仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target siliconpace_mac --parallel 4
open build/SiliconPace.app
```

首次打开可选择下载转录或合成模型。拖入音视频即可转录，拖入一段文字或文稿即可合成。右上角切换节能、均衡和全速。需要为其他客户端提供接口时，在「本地服务」启动 PaceAPI。详见[使用、存储和构建说明](docs/MACOS.md)。

## PaceTranscribe

`pacetranscribe` 支持 Full 和 Nano 模型。默认由 Metal 完成编码和解码。处理长录音时，Full 模型还可以让 Apple Neural Engine（ANE）与 GPU 并行编码。CPU 根据模型的量化布局和当前处理速度分配片段，无需预先跑 benchmark。

### 构建

准备 arm64 macOS、Xcode 工具链、CMake 3.22 或更高版本和 Python 3。首次获取源码可用 `gh repo clone kaichen/siliconpace`。以下命令均在仓库根目录执行。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pacetranscribe --parallel
build/pacetranscribe --help
```

### 转录一份录音

准备兼容的 GGUF 权重和音频，将示例路径替换为本地文件。程序直接读取 16 kHz 单声道、16 位 PCM WAV。其他格式需要 PATH 中提供 FFmpeg。加 `--pcm-only` 可拒绝需要 FFmpeg 转换的输入。每次转录使用新的输出目录。

```sh
build/pacetranscribe transcribe \
  --model models/cohere-transcribe-2-q8_0.gguf \
  --input data/input.wav -l zh --transcript-mode verbatim \
  --profile throughput --no-ane --output-dir runs/metal
```

| 输出文件 | 内容 |
| --- | --- |
| `transcript.txt` | 完整文本 |
| `segments.jsonl` | 按输入顺序排列的分段文本及采样边界 |
| `run.json` | 模型信息、运行配置、设备分工和耗时 |

### 用 ANE 和 GPU 并行处理长录音

需要 macOS 15 或更高版本。支持 Full Q8_0、Q3_K_S 和实验性的 Q4_0。首次生成 Core ML 编码器时需要 PATH 中的 `uv` 和 Xcode 的 `coremlcompiler`。

```sh
build/pacetranscribe transcribe \
  --model models/cohere-transcribe-2-q8_0.gguf \
  --input data/input.wav -l zh --transcript-mode verbatim \
  --profile throughput --ane-adaptive --pace balanced --output-dir runs/hybrid
```

首次缺少匹配的编码器时，PaceTranscribe 先用 Metal 完成本次转录，同时在后台从本地 GGUF 导出、编译并预加载 Core ML 包。准备通常需要几分钟，首次安装导出依赖可能需要联网。下次转录直接加载已完成的包，无需启动 Python 或 uv。

PaceTranscribe 默认将编码器放在 `~/.cache/siliconpace/pacetranscribe/coreml/`。每个 Full 模型约占 1.85 GiB。查看 `run.json` 的 `coreml_encoder.package_status` 确认缓存状态，查看 `coreml_encoder.coreml_jobs` 确认实际交给 Core ML 的片段数。详见[缓存、调度和实测结果](docs/ANE_ADAPTIVE.md)。

### 在同一进程转录多份录音

```sh
build/pacetranscribe worker --model models/cohere-transcribe-2-q8_0.gguf \
  --profile throughput --transcript-mode verbatim --ane-adaptive <<'JSONL'
{"id":1,"input":"data/short.wav","output_dir":"runs/short","language":"zh","ane":false,"enc_batch":1,"dec_batch":2}
{"id":2,"input":"data/long.wav","output_dir":"runs/long","language":"zh","dec_batch":32}
JSONL
```

Worker 读取本机可信的 JSONL。首行 `status=ready` 给出模型和 Metal 初始化耗时 `load_ms`。每行请求必须提供 `input` 和新目录 `output_dir`。可覆盖 `language`、`enc_batch`、`dec_batch`，也可用 `ane=false` 为这一条关闭 ANE。每条响应带回请求的 `id`，成功返回 `status=complete`，失败返回 `status=error` 和 `error`。关闭标准输入即可退出。

同一进程复用 GGUF 映射、分词器、Metal 管线和权重。同时指定 `--ane-adaptive` 和 `--ane-model-dir` 时，Worker 在就绪前加载已有的 Core ML 包，`ane_loaded` 返回加载结果。自动导出模式在首个需要 ANE 的请求中检查缓存。查看 `run.json` 中的 `coreml_encoder.reused` 和 `load_ms` 可确认复用情况。每次转录都有独立的 KV 缓存、输出和配速统计。更新权重或编码器包后，重启 Worker。

## PaceSpeech

[PaceSpeech](docs/PACESPEECH.md) 支持内置音色、自然语言朗读指令、文本文件和标准输入。准备 Apple Silicon Mac、Xcode 工具链、CMake 3.22+、Python 3 和 `uv`，在仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pacespeech
build/pacespeech prepare --prequantized --precision q8
build/pacespeech synthesize --text '早上好，今天的阳光很好，我们一起去公园散步吧。' \
  -l zh --voice 灵小柔 --pace balanced --output-dir runs/speech-demo
```

[Hugging Face 上的 PaceSpeech 权重](https://huggingface.co/k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech) 可免登录下载。上面的命令只取 Q8 包（约 1.15 GB），校验 SHA-256 后即可离线合成。使用混合 Q4（约 0.85 GB）时，准备和合成都传 `--precision q4`。如需 BF16 原件或本地量化，运行 `build/pacespeech prepare`。程序根据实际生成耗时和可用的 GPU 功耗数据选择批大小。

每次使用新输出目录。`speech.wav` 是 44.1 kHz 单声道 PCM 音频，`run.json` 记录原文、音色、权重、各批耗时和实时率（RTF）。

同一个进程需要连续合成多段文本时，使用 [`build/pacespeech worker`](docs/PACESPEECH.md#常驻-worker)。每行输入一个 JSON 请求，Worker 保留模型和已编译的扩散图，每条请求单独写入输出目录。关闭标准输入即可退出。

## PaceAPI

浏览器可以合成、试听、下载语音，也可以上传录音获取文本。服务提供 OpenAI 风格的 `/v1/audio/speech`、`/v1/audio/transcriptions` 和 `/v1/models`。两个引擎常驻。PaceTranscribe 根据录音长度选择解码批次和编码设备。合成默认返回完整文件，也可用 `stream: true` 接收连续的 PCM、MP3 或 Ogg/Opus 音频。

准备好上面的 Full Q8_0 模型、PaceTranscribe 和 PaceSpeech，再安装 Node.js 22+ 与支持 `fd:` 的 FFmpeg。

```sh
npm ci --prefix apps/paceapi --ignore-scripts
node apps/paceapi/server.mjs
```

打开 [本机语音工作台](http://127.0.0.1:8765/)。首次启动时，服务在 `~/.config/siliconpace/api.key` 生成访问密钥。详见[局域网部署、ANE 配置与 API 示例](docs/PACEAPI.md)。

## 测试

```sh
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

测试会跳过缺少本地模型或数据的用例。配置 CMake 时若已存在 PaceSpeech 的独立 Python 环境，CTest 会自动加入本地语音合成测试。若已构建本地 `third_party/CrispASR`，CMake 会增加对照测试。
