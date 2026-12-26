# PaceAPI

PaceAPI 在一台 Apple Silicon Mac 上提供语音合成与录音转录。浏览器和脚本共用同一组接口。服务只读取预先安装的本地模型，合成和转录都在服务机上完成。

## 启动

准备 Node.js 22+、支持 `fd:` 输入协议的 FFmpeg、CMake、Xcode 命令行工具和 `uv`。按 [PaceTranscribe 说明](../README.md#pacetranscribe) 将 Full Q8_0 权重放到 `models/cohere-transcribe-2-q8_0.gguf`。在仓库根目录执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pacetranscribe pacespeech --parallel 4
build/pacespeech prepare --precision q8
npm ci --prefix apps/paceapi --ignore-scripts
npm test --prefix apps/paceapi
node apps/paceapi/server.mjs --check
node apps/paceapi/server.mjs
```

首次准备 Ming 权重时使用 hf-mirror。首次启动服务时自动生成 `~/.config/siliconpace/api.key`，权限为 `0600`，重启后继续使用。可通过 `--key-file` 指定其他私有文件。打开 [语音工作台](http://127.0.0.1:8765/) 后，在右上角粘贴密钥。网页不将密钥写入浏览器存储。

默认只监听 `127.0.0.1:8765`。使用 `--host` 指定服务机的内网 IPv4，使用 `--port` 修改端口。网页和 `GET /health` 无需认证。所有 `/v1` 请求都需要 `Authorization: Bearer <API_KEY>`。服务使用 HTTP，只应在可信网络中使用。不要将端口映射到公网。

### 在内网 Mac 上常驻

在已登录的 macOS 用户会话中运行下列命令。示例使用 `en0`，请按实际网卡选择。安装程序记录当前 Node 和 FFmpeg 路径。切换运行环境或更改参数后重新执行安装命令。

```sh
LAN_IP=$(ipconfig getifaddr en0)
python3 apps/paceapi/install.py --host "$LAN_IP" --pace max --batch-size 4
curl --noproxy '*' "http://$LAN_IP:8765/health"
launchctl print "gui/$(id -u)/com.siliconpace.paceapi"
```

服务随用户登录启动，进程异常退出后由 `launchd` 重新拉起。macOS 可能要求允许 Node 接收入站连接。服务日志位于 `~/Library/Logs/SiliconPace/paceapi.log`。使用 `launchctl bootout --wait "gui/$(id -u)/com.siliconpace.paceapi"` 停止当前会话的服务。如需取消登录时启动，再将 `~/Library/LaunchAgents/com.siliconpace.paceapi.plist` 移出该目录。

### 启用 ANE

默认使用 Metal。若已有与当前 GGUF 匹配的编译包，启动时加上 `--ane-model-dir`。目录中应有 `encoder-m3500.json` 和 `encoder-m3500.mlmodelc`。首次导出可按 [ANE 缓存说明](ANE_ADAPTIVE.md) 运行带 `--ane-encoder-only` 的 CLI，在服务上线前完成导出和设备专门化，路径见 `run.json` 中的 `coreml_encoder.model_directory`。

```sh
python3 apps/paceapi/install.py --host "$LAN_IP" \
  --ane-model-dir "$ANE_DIR" --pace max --batch-size 4
```

- 服务默认使用 `--pace balanced --batch-size auto`。`--pace` 同时影响合成与转录。`--batch-size` 仅控制合成。专用 M4 上，可用 `max` 和 `4` 处理多句文本。短文本会按实际句数收缩批次。
- 合成复用同一 Ming Q8 Worker 和已编译的扩散图。首次遇到新批宽时仍可能有编译开销。中途取消合成会终止当前 Worker，下一次合成自动重新加载。
- 转录为每条录音启动独立的 Full Q8_0 CLI。单段录音直接走 Metal。已指定 ANE 包时，多段录音使用自适应调度。服务根据时长估计批次，原生调度器再依据运行中的设备速度分配片段。
- 同时最多接纳 4 个音频请求。推理串行执行，传输和音频转换可并行。超出上限返回 `429` 和 `Retry-After`。请求使用独立的临时目录，正常完成或取消后清理上传、音频和文本。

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

`directFallback` 默认关闭。启用后，`siliconpace-local` 可以在 HTTP 服务离线时直接调用本机的 Ming Q8 和 Full Q8_0 引擎。它复用同一套权重，需要可用的 Python 环境、原生可执行文件、Metal 和 FFmpeg。关闭该选项时也应移除 `siliconpace-local` 配置项。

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
| `speed`、`seed` | 语速为 0.25 到 4，默认 1。随机种子为无符号 32 位整数，默认 42。 |

### `POST /v1/audio/transcriptions`

请求体为 `multipart/form-data`。上传 1 个 `file` 并指定 `model=pacetranscribe`。也接受 `cohere-transcribe-2.0`、`whisper-1`。模型别名只适配客户端字段，实际运行的仍是本地模型。

- 文件上限为 256 MiB，解码后最长 2 小时。支持常用 WAV、MP3、M4A、FLAC、Ogg/Opus 等。可选 `language`，默认 `auto`。模型使用贪心解码，不支持非空 `prompt` 或非零 `temperature`。
- 默认 `response_format=json` 返回 `{"text":"…"}`。`text` 返回纯文本。`verbose_json` 增加 `task`、`language`、`duration` 和 `segments`。时间以秒计，表示模型切段边界。`language` 回显请求语言，`auto` 不代表已识别的语言代码。
- `Server-Timing` 中的 `queue` 和 `infer` 分别给出排队与推理毫秒数。`startup`、`ane`、`wait` 是可能重叠的子阶段。`X-SiliconPace-ANE-Chunks` 表示实际交给 Core ML 的片段数。

错误体使用 `{"error":{"message":"…","type":"…","code":400}}`。不支持实时音频流、实时字幕或词级时间戳。
