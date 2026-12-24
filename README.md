# FlashASR

FlashASR 在 Apple Silicon Mac 上本地运行 Cohere Transcribe 2。Metal 执行编码和解码。使用 Full Q8_0 时，可让 Core ML 与 Metal 并行编码，由 CPU 根据本次转录的进度分配工作。

## 构建

使用 arm64 macOS、Xcode 工具链、CMake 3.22 或更高版本和 Python 3。下列命令均在仓库根目录执行。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

测试会跳过缺少本地模型或数据的用例。若已构建本地 `third_party/CrispASR`，CMake 会增加对照测试。

## 转录

自行准备兼容的 GGUF 权重和音频。可以直接读取 16 kHz 单声道、16 位 PCM WAV，其他格式需在 PATH 中提供 FFmpeg。每次使用新的输出目录。

```sh
build/flashasr transcribe --model models/cohere-transcribe-2-q8_0.gguf \
  --input data/input.wav -l zh --transcript-mode verbatim --align none \
  --profile throughput --no-ane --output-dir runs/metal
```

## 启用 ANE 与 Metal 并行编码

使用 macOS 15 或更高版本、Xcode 的 `coremlcompiler` 和 uv。首次从同一份 Full Q8_0 权重导出并编译 Core ML 模型，输出目录应为空。

```sh
uv run --project tools/coreml --frozen python tools/coreml/export_encoder_v2.py \
  --model models/cohere-transcribe-2-q8_0.gguf --stages 6 --encoding w8-channel \
  --compile --output build/coreml/full-ane-v2-s6-w8-ch

build/flashasr transcribe --model models/cohere-transcribe-2-q8_0.gguf \
  --input data/input.wav -l zh --transcript-mode verbatim --align none \
  --profile throughput --ane-adaptive --output-dir runs/hybrid
```

调度器从正常转录学习本机速度，无需另跑 benchmark。结果写入 `transcript.txt`、`segments.jsonl` 和 `run.json`。详见[调度策略与实测](docs/ANE_ADAPTIVE.md)。
