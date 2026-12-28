# SiliconPace 架构

两款应用共享设备采样和退让策略，各自决定何时提交下一批工作。控制器只用本轮推理产生的信号，不需要单独跑 benchmark。

## 数据路径

| 应用 | CPU | 加速器 | 输出 |
| --- | --- | --- | --- |
| [PaceTranscribe](ANE_ADAPTIVE.md) | 读取 PCM、切段、计算 Mel、估计两端完工时间 | Metal 编解码。Full 可用 Core ML 并行编码 | 按输入顺序发布文本和分段 |
| [PaceSpeech](PACESPEECH.md) | Qwen2 分词、独立噪声序列、动态批处理和逆变换 | Metal 执行 Qwen2、扩散、聚合和 AudioVAE | 按输入顺序写入 WAV 或流式 PCM |
| [PaceAPI](PACEAPI.md) | SwiftNIO 接收 HTTP，分离传输、转码和推理 | 复用两个常驻引擎，串行使用设备 | 完整音频、流式音频、文本或 JSON |

PaceTranscribe 只读映射 GGUF。启用 `--ane-adaptive` 后，首批 Metal 编码与 Core ML 加载重叠。缺少匹配的编码器时，本次继续走 Metal，后台准备下次可用的包。CPU 用实际服务时间更新估计，只有缩短预计总耗时才向 GPU 增派编码任务。

CPU 将实数输入的首级 FFT 蝶形与取样合并，保持后续运算顺序。Full Q8_0 的默认多槽吞吐路径以 FP16 存储 Cross-KV，在同一线程组中以 FP32 累加交叉注意力。解码器小批次 8 行 Q8_0 投影直接由设备内存喂入 SIMD 矩阵寄存器，免除线程组权重暂存和循环同步；33 至 64 行 `ff.down` 复用同一块 Q8 权重，保留 FP32 激活和累加。在支持动态缓存的 Apple9 及以上 GPU（M3/M4+）上，Full 编码器打包注意力自动切换为直读 `packed` 缓冲区的低线程组内存路径。

PaceSpeech 只读映射 BF16、Q8 或混合 Q4 的 safetensors。未按字对齐的量化矩阵通过字节偏移读取，单独对齐必要的 BF16 字段。短序列投影统一直读权重，大矩阵乘法在 Apple9 及以上 GPU 自动切换为无线程组暂存的直读路径，在 Apple8 GPU 保留共享内存分块。每段拥有独立的 KV 区间、噪声序列和停止条件。AudioVAE 按真实长度拼接帧，张量索引将注意力与插值限制在各自片段内。CPU 用 Accelerate 完成逆变换和重叠相加。常驻 Worker 复用权重、Metal 管线与时间嵌入。

## 本地媒体处理

[PaceTranscribe 音频入口](../src/audio/pcm.mm)直接读取 16 kHz 单声道 PCM16 WAV。AudioToolbox 从可定位的文件描述符读取其他音频，AVFoundation 处理需要媒体轨道解析的本地影片。Swift 服务让独立的解码进程处理压缩上传，服务取消请求时会终止该进程。常驻模型只读取规范化的 PCM。

[容器适配模块](../src/audio/containers)静态链接进 PaceTranscribe。它从 WebM、Matroska、AVI 提取音轨，把压缩数据交回系统解码器，并使用 [oxideav-wma](https://github.com/OxideAV/oxideav-wma) 解码 WMA Standard。中间音轨存放在创建后立即解除文件名关联的临时文件中，关闭时释放。

[PaceAPI 编码器](../apps/paceapi/Sources/SpeechEncoder.swift)直接消费 Ming 输出的 44.1 kHz PCM。变速使用 AVAudioEngine 离线渲染。AudioToolbox 负责重采样、AAC、FLAC 和 Opus。Swift 在 Ogg 末页记录有效采样数。MP3 使用仅启用编码的 [LAME](https://lame.sourceforge.io/)，构建时校验源码 SHA-256。每个请求独占编码状态，慢客户端通过同步写入向合成 Worker 传递背压。

## 共享采样

[pace.h](../include/siliconpace/pace.h) 定义 C ABI。[实现](../src/pace/pace.mm) 编译一次，直接链接进两个原生引擎，也可生成 `libsiliconpace_pace.dylib` 供 [ctypes](../tools/ming_reference/pace.py) 调用。

配置 CMake 后，运行 `cmake --build build --target siliconpace_pace` 可单独构建采样库。C 和 C++ 可链接 `siliconpace_pace` 目标，最小示例见 [pace.c](../tests/pace.c)。直接使用 Python 绑定时，将 `SILICONPACE_PACE_LIB` 指向 `build/libsiliconpace_pace.dylib` 的绝对路径。

1. 调用 `sp_pace_create()` 建立采样订阅。由同一个提交线程负责读取和销毁。常驻 Worker 在每次请求前调用 `sp_pace_reset()` 重新取基线，清空压力状态，排除请求之间的空闲时间。
2. 在已有的工作边界调用 `sp_pace_read()`。两次成功读数至少相隔 100 ms。返回 0 时保留累计 GPU 执行时间，返回 1 时清零并处理新样本。两个原生引擎都能提供命令缓冲区的 GPU 执行时间。外部调用者无法获取时传入 -1。
3. `sp_pace_budget()` 返回相对正常工作预算的比例。任务结束调用 `sp_pace_destroy()`。

IOReport 提供整机 GPU 能量和内存控制器 DCS 读写字节。能量差除以纳秒得到 W，字节差除以纳秒得到十进制 GB/s。总流量只使用总读写计数器。CPU、GPU 和 ANE 各域单列。系统热状态来自 [ProcessInfo](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum)。

## 退让与恢复

| 模式 | 常态 | 前台或带宽压力 | 严重或危急热状态 |
| --- | ---: | ---: | ---: |
| `eco` | 80% | 65% | 50% |
| `balanced`（默认） | 100% | 80% | 50% |
| `max` | 100% | 100% | 50% |

比例作用于当前调度预算，表示目标工作时间占比。转录开启 ANE 自适应并发时，CPU 先按实测交付速度估计 Metal 占比。在 ANE 活跃期间，`balanced` 仅对 GPU 使用表中 `eco` 的比例。GPU 完工预测和实际提交使用相同比例。ANE 排空或回退后立即恢复请求的档位。转录端缩短 Metal 提交、限制 Mel 预处理并行度，合成端在生成片段间隙让出执行时间，并限制自动并发数。

常驻转录在 `max` 下复用 Core ML 时，先观察本次请求里的 ANE 交付。连续四个有效间隔及其平滑值都在本轮最快平滑值的 105% 以内、系统热状态保持正常、无外部压力，且已测的 CPU 平均流量未超过 ANE 时，GPU 可以取消额外等待。任一条件失效，GPU 恢复并发保护，新增的 Metal 编码任务沿用启动时的两批上限。这样可以避免把共享内存争用导致的 ANE 失速误判为 GPU 有余量。该策略优先缩短 `max` 耗时，可能增加 GPU 能耗。

[压力判断](../src/pace/pressure.hpp) 分开处理三个信号。前台应用持续使用至少半个 CPU 核时触发前台退让。本进程 CPU 用量较低时，关注 CPU 域流量相对本轮平滑基线的持续上升。如果任务启动时已经存在高负载，还会检查 GPU 忙碌时 CPU 域是否持续占总带宽的 60% 以上。本进程 GPU 忙时占比很低时，关注 GFX 域仍接近本轮繁忙水平的流量。连续两次高读数触发，连续三次正常读数恢复。热状态单独处理，立即生效。

`run.json` 的 `pace` 记录模式、时间加权的功率和流量均值、热状态峰值、各类压力采样数和等待时间。转录还记录每种实际解码提交长度的次数。不同压力可能同时存在，不能把分类次数直接相加。

## 限制

- DCS 是硬件域计数。外部争用是根据本进程忙时推断的信号，无法逐进程分摊带宽或功耗。前台 CPU 只测当前前台主进程，未记录其名称、PID 或输入内容。
- IOReport 是可选的系统接口。缺少通道时 C 返回负值，JSON 写入 `null`。缺少 GPU 忙时就跳过 GFX 争用判断。其余信号独立生效。
- 调度策略不改模型、量化参数或停止条件。不同后端分工与批处理形状仍可能引入数值差异。验证切片时应固定编码路由，验证合成时应固定种子和批大小。
