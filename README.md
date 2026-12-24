# SiliconPace

SiliconPace 为 Apple Silicon Mac 开发本地 AI 工具。首个应用 [PaceTranscribe](apps/pacetranscribe/main.cpp) 使用 Cohere Transcribe 2 将音频转成文字。模型推理和音频处理都在 Mac 上完成。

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

准备兼容的 GGUF 权重和音频，将示例路径替换为本地文件。程序直接读取 16 kHz 单声道、16 位 PCM WAV。其他格式需要 PATH 中提供 FFmpeg。每次转录使用新的输出目录。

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
  --profile throughput --ane-adaptive --output-dir runs/hybrid
```

首次缺少匹配的编码器时，PaceTranscribe 先用 Metal 完成本次转录，同时在后台从本地 GGUF 导出、编译并预加载 Core ML 包。准备通常需要几分钟，首次安装导出依赖可能需要联网。下次转录直接加载已完成的包，无需启动 Python 或 uv。

全新安装默认将编码器放在 `~/.cache/siliconpace/pacetranscribe/coreml/`。每个 Full 模型约占 1.85 GiB。查看 `run.json` 的 `coreml_encoder.package_status` 确认缓存状态，查看 `coreml_encoder.coreml_jobs` 确认实际交给 Core ML 的片段数。详见[缓存、调度和实测结果](docs/ANE_ADAPTIVE.md)。

### 从 FlashASR 升级

将命令中的 `build/flashasr` 换为 `build/pacetranscribe`，原有 `transcribe` 参数不变。若只有旧缓存目录 `~/.cache/flashasr/`，程序会继续使用它。已有的兼容 Core ML 包无需重新导出。环境变量改用 `PACETRANSCRIBE_*`，未设置时仍读取对应的 `FLASHASR_*`。

## 测试

```sh
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

测试会跳过缺少本地模型或数据的用例。若已构建本地 `third_party/CrispASR`，CMake 会增加对照测试。
