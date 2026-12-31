# SiliconPace for Mac

在 Apple Silicon 上使用 SwiftUI 和 AppKit。音频转录和语音合成直接调用本机引擎。只在其他客户端需要访问时启动 PaceAPI。

## 初次使用

1. 打开应用时无需联网。在「音频转录」或「语音合成」点「准备模型」，确认后只下载该功能所选的版本。在「本地服务」点「准备模型」时，会列出两项功能中仍缺少的模型。Full Q8 和 Ming Q8 合计约 3.46 GB，Nano Q8 和 Ming 混合 Q4 合计约 1.36 GB。
2. 应用优先查找匹配的本机副本，包括 Hugging Face 缓存和 PaceSpeech 量化缓存。从仓库的 `build/` 启动时也会检查该仓库的 `models/`。预计下载量按候选文件的大小计算，校验失败会补下载。
3. 默认下载源为 HF Mirror。镜像失败时尝试 Hugging Face，也可以直接选择 Hugging Face。每个版本固定到具体仓库修订和 SHA-256。模型就绪前可以离开模型库，取消后可回到原条目继续下载。

在「模型库」点击「使用」切换版本。在模型的「…」菜单中可以查看来源、导入、校验、定位或移到废纸篓。转录选择匹配的 GGUF 文件，合成选择包含 `config.json`、`model.safetensors` 和分词器文件的 [PaceSpeech Q8 或 Q4 文件夹](https://huggingface.co/k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech)。导入会创建独立副本。校验失败的版本会停用，可点「修复」或重新导入。任务或服务使用中的模型不可移除。

## 音视频格式

转录读取第一条音轨。系统解码器按内容识别文件，上传和本地导入使用同一套采样与声道混合规则。多声道音频保留中置对白，忽略已标记的低频效果声道。

| 文件或容器 | 音轨 |
| --- | --- |
| WAV、AIFF、AIF、AIFC、CAF | PCM，含常用浮点或整数采样 |
| MP3、AAC、M4A、M4B、FLAC、AMR | MPEG 音频、ADTS、AAC、ALAC、FLAC、AMR |
| Ogg、Opus | Opus、Vorbis、FLAC |
| MP4、M4V、MOV、MPEG、MPG、TS | 系统支持的本地音轨，如 AAC 和 MPEG Layer II |
| WebM、MKV | Opus、Vorbis、AAC、MP3、FLAC、常见 PCM |
| AVI | PCM、MP3、常见 AAC |
| WMA、ASF | WMA Standard v1 / v2，单声道或立体声 |

文件扩展名不能确定内部编码。预览由 AVFoundation 提供，某些文件可以转录但无法直接预览。受保护的媒体、外部播放列表和不支持的音轨会返回错误。

## 工作台

- **音频转录**。将一个或多个音视频文件拖到窗口，或在访达中选「打开方式 → SiliconPace」。选择语言和转录风格再开始。完成后可以拷贝全文、按时间分段回听、导出 TXT，或把结果送到语音合成。批量转录按顺序执行。取消保留已经完成的项目。
- **重新转录**。打开转录项目或右键点击项目，选「重新转录…」。原文件仍在时，可重新选择模型、资源档位、识别语言和转录风格。结果另存为新项目，保留原记录和工作台设置。
- **语音合成**。拖入选中的文字、TXT、Markdown 或 RTF 文稿，也可粘贴或直接键入。选择音色或自定义朗读指令，生成后点波形定位，导出 WAV，或送回转录。更改音色后会标出上次生成时的配置。
- **最近项目**。点击项目打开结果。右键可在访达中显示文件或将项目移到废纸篓。转录项目引用原始媒体，移动原文件后仍可打开已保存的文字。合成项目保留输入文稿与音频。
- **性能参数**。项目结果显示实时倍率和 RTF。转录用引擎总耗时，合成用生成耗时，除以音频时长得到 RTF。实时倍率是它的倒数。展开「性能参数」可查看阶段耗时、内存占用、批量和配速统计。
- **资源档位**。工具栏切换节能、均衡和全速，分别对应 `eco`、`balanced` 和 `max`。档位在下一个任务生效。查看项目顶部可确认本次实际档位，转录结果还显示是否用到了 ANE。

| 快捷键 | 操作 |
| --- | --- |
| ⌘1 / ⌘2 | 打开转录 / 合成 |
| ⌘3 / ⌘4 / ⌘5 | 打开模型库 / 服务 / 最近项目 |
| ⌘O / ⇧⌘O | 导入当前工具 / 另一工具的文件 |
| ⌘N | 新建项目或文稿 |
| ⌘Return / ⌘. | 开始 / 取消任务 |
| ⌘S | 导出当前结果 |

## 本地服务

先各准备一个转录和合成模型。在「本地服务」里选地址和端口，然后点「启动服务」。默认只监听 `127.0.0.1:8765`。就绪后拷贝以 `/v1` 结尾的地址和访问密钥，或打开网页工作台。接口和请求示例见 [PaceAPI](PACEAPI.md)。

运行配置与下一次任务的设置分开显示。更改模型或档位后可从服务页重启，忙时可选择「空闲后重启」。关闭窗口可保留服务，退出应用会停止本应用启动的服务。应用不会接管终端或 LaunchAgent 已启动的进程。

## 数据位置

应用数据位于 `~/Library/Application Support/SiliconPace/`。

| 路径 | 用途 |
| --- | --- |
| `Models/` | 校验完成的模型副本 |
| `Transfers/` | 暂存文件和断点续传数据 |
| `Projects/` | 输入文稿、原文件位置、输出与运行记录 |
| `api.key` | 此应用专用访问密钥，首次启动服务时生成，权限为 `0600` |
| `PaceAPI.log`、`Download.log` | 本机服务与下载诊断 |

## 构建和验证

准备 arm64 Mac、Xcode、CMake 3.22+、Python 3.10+ 和 Rust 1.95+（含 Cargo）。在仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target siliconpace_mac --parallel 4
open build/SiliconPace.app
```

应用内置 Swift 服务、两个 C++ / Metal 引擎和带 SHA-256 的模型清单。模型单独下载。首次构建需要网络获取 SwiftPM、Cargo 锁定的依赖及校验过的 LAME 源码。构建只静态链接 MP3 编码器。用户无需自行安装语言运行时或媒体工具。可将应用拖到「应用程序」。仅更改界面时，运行 `python3 -B apps/macos/Tools/build.py build --quick` 复用应用图标并刷新引擎。

独立的 QA 应用使用另一个 bundle ID。在已登录的图形会话中运行以下命令，测试结果和应用自身的截图会写入隔离目录。默认测试会安装 Nano Q8 和 Ming 混合 Q4。只看界面时可将循环改为仅执行 `layout`。

```sh
python3 -B apps/macos/Tools/build.py build --test
qa="$PWD/.agents/out/mac-check-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$qa"
for test in layout install workflow service; do
    python3 scripts/with_gpu_lock.py -- /usr/bin/open -g -n -W \
      --env PACE_TEST_ROOT="$qa" --env PACE_SCENARIO="$test" "$PWD/build/SiliconPace QA.app"
    cat "$qa/Checks/$test.status"
    grep -qx passed "$qa/Checks/$test.status" || break
done
```

## 限制

- 这是本机构建的 ad-hoc 签名应用，未做 Developer ID 公证。Swift 界面以 macOS 15 为起点。打包工具会读取所有内置二进制的部署版本，取最高值写入 `LSMinimumSystemVersion`。权重与编译后的 Core ML 包单独存储。
- Full 模型的长音频可用 ANE。首次从 GGUF 自动构建 Core ML 缓存需要 `uv` 和 Xcode，首次准备依赖可能需要网络。准备过程中转录走 GPU。服务只在启动时复用已就绪的包。缓存详见 [ANE 说明](ANE_ADAPTIVE.md)。
- 实验性 Full Q4_0 和 Q3_K_S 默认折叠，长录音可能丢字。
- 未生成的文稿只在当前会话保留。退出前请先生成或另存文字。局域网服务使用明文 HTTP，仅在可信网络中开启。
