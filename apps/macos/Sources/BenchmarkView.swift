import SwiftUI

struct BenchmarkView: View {
    let item: Project
    let run: RunBenchmark
    @Environment(Studio.self) private var studio
    private var expanded: Bool { studio.benchmarkProjectID == item.id }

    var body: some View {
        VStack(spacing: 12) {
            HStack(spacing: 12) {
                if let speed = run.speedMultiplier {
                    headline("实时倍率", String(format: "%.1f×", speed))
                }
                if let rtf = run.rtf {
                    headline("RTF", String(format: "%.3f", rtf))
                        .help(item.kind == .speech ? "生成耗时 ÷ 音频时长" : "引擎总耗时 ÷ 音频时长")
                }
                if let generation = run.generationSeconds {
                    headline("生成耗时", seconds(generation))
                } else if run.totalSeconds > 0 {
                    headline("总耗时", seconds(run.totalSeconds))
                }
                if let peak = run.peakBytes { headline("进程内存峰值", Format.size(peak)) }
                else if let metal = run.metalBytes { headline("Metal 峰值", Format.size(metal)) }
                if let rate = run.tokensPerSecond {
                    headline("解码 Tokens/s", String(format: "%.1f", rate))
                } else if let ane = run.aneJobs, let gpu = run.metalJobs {
                    headline("ANE / GPU", "\(ane) / \(gpu)")
                }
                Spacer(minLength: 0)
                Button {
                    withAnimation(.easeInOut(duration: 0.18)) {
                        studio.benchmarkProjectID = expanded ? nil : item.id
                    }
                } label: {
                    HStack(spacing: 4) {
                        Text("性能参数")
                        Image(systemName: expanded ? "chevron.up" : "chevron.down").font(.caption.bold())
                    }
                }.buttonStyle(.link).fixedSize().accessibilityValue(expanded ? "已展开" : "已收起")
            }
            if expanded {
                Divider()
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 20), count: 3), spacing: 7) {
                    field("设备", run.device)
                    field("后端", run.backend)
                    if run.audioSeconds > 0 { field("音频", seconds(run.audioSeconds)) }
                    field("启动", ms(run.startupMS))
                    field("梅尔频谱", ms(run.melMS))
                    field("编码", ms(run.encoderMS))
                    field("交叉注意力准备", ms(run.crossSetupMS))
                    field("解码", ms(run.decodeMS))
                    field("Tokens", run.tokens.map(String.init))
                    field("分块", run.chunks.map(String.init))
                    field("编码批量", run.encoderBatch.map(String.init))
                    field("解码批量", run.decoderBatch.map(String.init))
                    field("ANE 任务", run.aneJobs.map(String.init))
                    field("GPU 任务", run.metalJobs.map(String.init))
                    if run.peakBytes != nil { field("Metal 峰值", run.metalBytes.map(Format.size)) }
                    if item.kind == .speech {
                        field("加载", run.loadSeconds.map(seconds))
                        field("GPU", run.gpuSeconds.map(seconds))
                        if run.generationSeconds != nil && run.totalSeconds > 0 {
                            field("总耗时", seconds(run.totalSeconds))
                        }
                        field("片段", run.fragments.map(String.init))
                        field("批次", run.batchCount.map(String.init))
                        field("步数", run.steps.map(String.init))
                        field("采样率", run.sampleRate.map { "\($0) Hz" })
                        field("GPU 估算能耗", run.gpuJoules.map { String(format: "%.1f J", $0) })
                    }
                    field("配速等待", ms(run.waitMS))
                    if let pressure = run.pressureSamples, let count = run.samples, count > 0,
                       (0...count).contains(pressure) {
                        field("压力采样", "\(pressure) / \(count)")
                    }
                    field("GPU 功耗", run.gpuWatts.map { String(format: "%.1f W", $0) })
                    field("带宽", run.bandwidth.map { String(format: "%.1f GB/s", $0) })
                }
                .font(.callout)
            }
        }.monospacedDigit().padding(.horizontal, 18).padding(.vertical, 12)
    }

    private func seconds(_ value: Double) -> String { String(format: "%.2f 秒", value) }
    private func ms(_ value: Double?) -> String? { value.map { String(format: "%.1f ms", $0) } }

    private func headline(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.headline)
        }.lineLimit(1).minimumScaleFactor(0.85).frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private func field(_ title: String, _ value: String?) -> some View {
        if let value {
            HStack(spacing: 4) {
                Text(title).foregroundStyle(.secondary)
                Spacer(minLength: 0)
                Text(value).help(value)
            }.lineLimit(1).minimumScaleFactor(0.85)
        }
    }
}
