# PaceAPI

PaceAPI 用 Swift 和 SwiftNIO 在 Apple Silicon Mac 上提供 HTTP/1.1 服务。浏览器、OpenAI 风格客户端和 OpenClaw 共用同一组接口。服务只读取已准备的本地模型，合成和转录都在服务机上完成。

## 启动

使用 [SiliconPace for Mac](MACOS.md) 时，可在「本地服务」选择监听地址和端口，启动后拷贝地址和密钥。应用有独立的模型目录与密钥。以下命令适用于单独运行的服务。

准备支持 `fd:` 输入协议的 FFmpeg、CMake 3.22+、Xcode（Swift 6.2+）和构建用 Python 3.10+。按 [PaceTranscribe 说明](../README.md#pacetranscribe) 将 Full Q8_0 权重放到 `models/cohere-transcribe-2-q8_0.gguf`。在仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target paceapi --parallel 4
build/pacespeech prepare --precision q8
build/paceapi --check
build/paceapi
```

命令行可通过 `--asr-model <GGUF 文件>`、`--speech-model <Ming 模型目录>` 和 `--speech-precision q8|q4` 指定已下载的权重。默认使用 Full Q8_0 和 Ming Q8。

命令行首用时用 `prepare` 获取 [Ming Q8 包](PACESPEECH.md#首次准备)。已有匹配的本地量化缓存和原件时可跳过。`--check` 检查网页、可执行文件、FFmpeg 协议、分词器及权重布局，并读取或创建 `~/.config/siliconpace/api.key`（权限 `0600`）。可用 `--key-file` 指定其他私有文件。打开 [语音工作台](http://127.0.0.1:8765/) 后，在右上角粘贴密钥。网页不会将密钥写入浏览器存储。

默认只监听 `127.0.0.1:8765`。使用 `--host` 指定服务机的内网 IPv4，使用 `--port` 修改端口。网页和 `GET /health` 无需认证。所有 `/v1` 请求都需要 `Authorization: Bearer <API_KEY>`。服务使用 HTTP，只应在可信网络中使用。不要将端口映射到公网。

### 在内网 Mac 上常驻

在已登录的 macOS 用户会话中运行以下命令。示例使用 `en0`，请按实际网卡选择。**升级已有 LaunchAgent** 时，先构建新版本，再沿用原来的地址、端口、密钥路径和模型参数重新运行安装器。安装器会先调用 `build/paceapi --check`，通过后才替换旧任务。`launchd` 直接运行 Swift 二进制文件。

```sh
LAN_IP=$(ipconfig getifaddr en0)
python3 apps/paceapi/install.py --host "$LAN_IP" --pace max --batch-size 4
curl --noproxy '*' "http://$LAN_IP:8765/health"
launchctl print "gui/$(id -u)/com.siliconpace.paceapi"
```

服务随用户登录启动，进程异常退出后由 `launchd` 重新拉起。macOS 可能要求允许 PaceAPI 接收入站连接。服务日志位于 `~/Library/Logs/SiliconPace/paceapi.log`。使用 `launchctl bootout --wait "gui/$(id -u)/com.siliconpace.paceapi"` 停止当前会话的服务。如需取消登录时启动，再将 `~/Library/LaunchAgents/com.siliconpace.paceapi.plist` 移出该目录。

### 启用 ANE

默认使用 Metal。若已有与当前 GGUF 匹配的编译包，启动时加上 `--ane-model-dir`。目录中应有 `encoder-m3500.json` 和 `encoder-m3500.mlmodelc`。首次导出可按 [ANE 缓存说明](ANE_ADAPTIVE.md) 运行带 `--ane-encoder-only` 的 CLI，在服务上线前完成导出和设备专门化，路径见 `run.json` 中的 `coreml_encoder.model_directory`。

```sh
python3 apps/paceapi/install.py --host "$LAN_IP" \
  --ane-model-dir "$ANE_DIR" --pace max --batch-size 4
```

- 服务默认使用 `--pace balanced --batch-size auto`。`--pace` 同时影响合成与转录。`--batch-size` 仅控制合成。专用 M4 上，可用 `max` 和 `4` 处理多句文本。短文本会按实际句数收缩批次。
- 启动时并行加载两个常驻 Worker，复用权重映射和 Metal 管线。合成复用时间嵌入。35 秒内的录音走 Metal。配置 `--ane-model-dir` 后，转录 Worker 在就绪前加载 Core ML 编码器。若加载失败，将在收到长录音时重试。原生调度器根据设备实测速率分配片段。
- ANE 混合转录默认最多 32 个解码槽。仅在 `max`、预计至少 48 段且开始推理时可用内存至少 2 GiB 的情况下提高到 48 槽。`X-SiliconPace-Decoder-Slots` 返回这次请求的解码槽上限。
- `GET /health` 返回 `busy`、`speech_loaded` 和 `transcription_loaded`。推理中断或超时后，服务终止对应的 Worker。下一次同类请求自动重载，另一侧保留已加载的模型。更换模型或 Core ML 包后需重启服务。
- 最多接纳 4 个音频请求。推理串行执行，传输和转码可并行。超额返回 `429` 和 `Retry-After`。请求使用独立临时目录，正常完成或取消后清理。默认请求期限为 300 秒，可用 `--timeout-ms` 设置。收到 SIGTERM 或 SIGINT 时，服务停止接收新连接，为在途任务保留最多 30 秒。

## 客户端接入

将 OpenAI 风格客户端的 Base URL 设为 `http://<服务机内网地址>:8765/v1`。TTS 模型填 `pacespeech`，ASR 模型填 `pacetranscribe`。以下示例在服务机上使用本机地址。监听内网地址时，把 `BASE` 改为对应的内网 URL。

```sh
BASE=http://127.0.0.1:8765/v1
KEY=$(cat "$HOME/.config/siliconpace/api.key")
auth_header() { printf 'Authorization: Bearer %s\n' "$KEY"; }

auth_header | curl -fsS -H @- "$BASE/models"

auth_header | curl -fsS -H @- "$BASE/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"pacespeech","input":"你好，今天下午三点开会。","voice":"灵小柔","language":"zh","response_format":"wav"}' \
  -o speech.wav

auth_header | curl -fsS -H @- "$BASE/audio/transcriptions" \
  -F model=pacetranscribe -F file=@speech.wav -F language=zh -F response_format=verbose_json
```

### 边合成边播放

以下示例使用上面的 `auth_header` 和 `BASE`。安装了 `ffplay` 的客户端可以直接播放 24 kHz 单声道 PCM。

```sh
auth_header | curl -fsS -N -H @- "$BASE/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"pacespeech","input":"雨停了。我们一起去公园走走吧。","stream":true,"response_format":"pcm"}' \
  | ffplay -nodisp -autoexit -loglevel error -f s16le -ar 24000 -ch_layout mono -i pipe:0
```

客户端应逐块读取响应。HTTP 分块边界与句子、编码帧和采样点均无固定对应关系。MP3 和 Ogg/Opus 各使用一个连续编码器，整条响应交给同一个解码器。服务在首句完成前即可发送语音前缀。`Server-Timing` 中的 `first_audio` 从开始推理记到服务写出首批编码数据，排队、网络传输、前导静音和播放器缓冲另计。

### OpenClaw 同机接入

在 OpenClaw 2026.7.1 实测。将 [OpenClaw 插件](../apps/paceapi/openclaw.mjs) 加载到与 PaceAPI 同一台 Mac、同一用户的网关。插件通过系统网卡核对服务地址，使用本地 `~/.config/siliconpace/api.key` 认证，不读取云端提供方的密钥。语音消息使用 Ogg/Opus，普通音频文件使用 MP3。

把下列字段合并到现有配置。保留其他插件和模型，在 `plugins.allow` 和 `plugins.load.paths` 中追加条目。把示例路径替换为真实绝对路径，`host` 填 PaceAPI 监听的本机 IPv4。示例保留已配置的 OpenAI 和 Google 服务作为回退，按实际服务调整列表。

```json
{
  "plugins": {
    "allow": ["paceapi", "openai", "google"],
    "load": { "paths": ["/path/to/siliconpace/apps/paceapi/openclaw.mjs"] },
    "entries": {
      "paceapi": {
        "enabled": true,
        "config": { "host": "127.0.0.1", "port": 8765, "directFallback": true }
      }
    }
  },
  "messages": {
    "tts": {
      "auto": "inbound",
      "provider": "paceapi",
      "timeoutMs": 60000,
      "providers": { "paceapi": {}, "openai": {}, "google": {}, "siliconpace-local": {} }
    }
  },
  "agents": {
    "defaults": {
      "voiceModel": {
        "primary": "paceapi/pacespeech",
        "fallbacks": [
          "openai/gpt-4o-mini-tts",
          "google/gemini-3.1-flash-tts-preview",
          "siliconpace-local/pacespeech"
        ]
      }
    }
  },
  "tools": {
    "media": {
      "audio": {
        "enabled": true,
        "models": [
          { "provider": "paceapi", "model": "pacetranscribe", "timeoutSeconds": 100 },
          { "provider": "openai", "model": "gpt-4o-transcribe", "timeoutSeconds": 25 },
          { "provider": "google", "timeoutSeconds": 25 },
          { "provider": "siliconpace-local", "model": "pacetranscribe", "timeoutSeconds": 120 }
        ]
      }
    }
  }
}
```

`inbound` 只为收到的语音消息自动生成语音回复。回退由 OpenClaw 控制。**如果配置云端回退，主服务失败时，文本或录音可能交给云端服务处理。**

`directFallback` 默认关闭。启用后，`siliconpace-local` 可通过 `build/paceapi --direct` 离线调用 Ming Q8 或 Full Q8_0。该路径只启动所需引擎，使用标准输入和输出，不监听端口。适配器脚本由 OpenClaw 网关加载，PaceAPI 本身无需 JavaScript 运行时。关闭该选项时也应移除 `siliconpace-local` 配置项。

使用和网关相同版本的 CLI 校验配置与运行状态。以下命令仅在本机合成音频，不对外发送消息。

```sh
openclaw config validate
openclaw gateway call tts.status --json
openclaw gateway call tts.convert --params '{"text":"你好，今天下午三点开会。","channel":"telegram"}' --json
```

### `POST /v1/audio/speech`

请求体为 JSON，返回音频字节。

| 字段 | 用法 |
| --- | --- |
| `model` | 必填。`pacespeech`。也接受 `ming-3.0-tts-0.5b` 和 `tts-1`。 |
| `input` | 必填。非空文本，最多 4,096 个 UTF-16 单元，整个 JSON 最多 64 KiB。 |
| `voice` | 默认自动选择，可填 `灵小柔`、`灵楷`、`US_Emma`、`UK_George` 或 `UK_Charlotte`。`alloy` 映射到本地自动音色。 |
| `instructions` | 自由朗读指令。与指定的 Ming 音色互斥。 |
| `language` | 默认 `auto`。支持 `zh en ja ko de es fr`。 |
| `response_format` | 默认 `mp3`。支持 `wav`、`opus`、`pcm`、`flac`、`aac`。WAV 为 44.1 kHz 单声道。裸 PCM 为 24 kHz、单声道、有符号 16 位小端。 |
| `stream` | 布尔值，默认 `false`。设为 `true` 时可选 `pcm`、`mp3`（默认）或 `opus`（Ogg 容器），以 HTTP 分块传输。此时无 `Content-Length` 和整段时长响应头。 |
| `speed`、`seed` | 语速为 0.25 到 4，默认 1。随机种子为无符号 32 位整数，默认 42。 |

### `POST /v1/audio/transcriptions`

请求体为 `multipart/form-data`。上传 1 个 `file` 并指定 `model=pacetranscribe`。也接受 `cohere-transcribe-2.0`、`whisper-1`。模型别名只适配客户端字段，实际运行的仍是本地模型。

- 文件上限为 256 MiB，解码后最长 2 小时。支持常用 WAV、MP3、M4A、FLAC、Ogg/Opus 等。可选 `language`，默认 `auto`。模型使用贪心解码，不支持非空 `prompt` 或非零 `temperature`。
- 默认 `response_format=json` 返回 `{"text":"…"}`。`text` 返回纯文本。`verbose_json` 增加 `task`、`language`、`duration` 和 `segments`。时间以秒计，表示模型切段边界。`language` 回显请求语言，`auto` 不代表已识别的语言代码。
- 16 kHz 单声道 PCM16 WAV 通过格式、数据长度和时长检查后可以直读。其他输入经 FFmpeg 通过只允许 `fd:` 的描述符解码。服务端始终以 `--pcm-only` 启动转录 Worker，无法识别的输入直接报错。
- `Server-Timing` 中的 `upload`、`decode_audio`、`queue` 和 `infer` 分别给出服务收到请求后读取上传、音频预处理、排队与推理的毫秒数。`startup`、`ane_load`、`ane`、`wait` 分别表示请求初始化、Core ML 加载、ANE 服务跨度和退让等待，可能相互重叠。`X-SiliconPace-ANE-Chunks` 表示实际交给 Core ML 的片段数。`X-SiliconPace-ANE-Reused: 1` 表示复用了常驻编码器。

错误体使用 `{"error":{"message":"…","type":"…","code":400}}`。流式合成开始后如果发生错误，服务中断响应，客户端应丢弃未完成的文件。转录接收完整音频文件，暂不支持实时字幕或词级时间戳。
