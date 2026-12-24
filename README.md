# FlashASR

FlashASR 在 Apple Silicon Mac 上本地运行 Cohere Transcribe 2。Metal 执行编码和解码。Full Q8_0、Q3_K_S 和实验性的 Q4_0 可让 Core ML 与 Metal 并行编码。CPU 根据模型的量化布局和实时处理速度分配工作。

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

使用 macOS 15 或更高版本。CLI 内置导出脚本。首次生成包需要 PATH 中的 `uv` 和 Xcode 的 `coremlcompiler`。直接运行转录命令即可。

```sh
build/flashasr transcribe --model models/cohere-transcribe-2-q8_0.gguf \
  --input data/input.wav -l zh --transcript-mode verbatim --align none \
  --profile throughput --ane-adaptive --output-dir runs/hybrid
```

首次没有匹配包时，Metal 直接转录。后台进程从本地 GGUF 导出、编译并预加载 Core ML 编码器，通常需要几分钟。准备期间再次转录会继续使用 Metal。缓存就绪后，下一次运行直接加载编译包，无需启动 Python 或 uv。每个 Full 模型在 `~/.cache/flashasr/coreml/` 下约占 1.85 GiB，转换过程中还会使用临时空间。

结果写入 `transcript.txt`、`segments.jsonl` 和 `run.json`。查看 `run.json` 的 `coreml_encoder.package_status` 确认准备进度，查看 `coreml_jobs` 确认实际分工。调度器从正常转录学习本机速度，无需另跑 benchmark。详见[缓存规则、调度策略与实测](docs/ANE_ADAPTIVE.md)。
