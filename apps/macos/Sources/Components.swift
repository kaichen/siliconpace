import SwiftUI
import AVFoundation
import Observation

extension Color {
    static let panel = Color(nsColor: .controlBackgroundColor)
    static let separatorLine = Color(nsColor: .separatorColor)
    static let ocean = Color(red: 0.08, green: 0.51, blue: 0.98)
}

struct WaveArt: View {
    @Environment(\.colorScheme) private var scheme
    var body: some View {
        Canvas(rendersAsynchronously: false) { context, size in
            let colors = [
                Color(red: 0.53, green: 0.34, blue: 1),
                Color(red: 0.27, green: 0.35, blue: 1),
                Color(red: 0.06, green: 0.60, blue: 1),
                Color(red: 0, green: 0.80, blue: 0.85),
            ]
            let center = size.height * 0.5
            let fill = GraphicsContext.Shading.linearGradient(Gradient(colors: colors),
                startPoint: CGPoint(x: size.width * 0.15, y: 0), endPoint: CGPoint(x: size.width * 0.86, y: 0))
            let layers = 56
            for layer in 0...layers {
                let t = Double(layer) / Double(layers)
                var path = Path()
                for step in 0...240 {
                    let x = Double(step) / 240
                    let y = Self.height(x: x, phase: t)
                    let point = CGPoint(x: size.width * x, y: center + y * size.height)
                    if step == 0 { path.move(to: point) } else { path.addLine(to: point) }
                }
                context.opacity = (scheme == .dark ? 0.75 : 0.65) * (0.46 + 0.54 * abs(2 * t - 1))
                context.stroke(path, with: fill, style: StrokeStyle(lineWidth: max(0.65, size.height / 160), lineCap: .round))
            }
        }
        .accessibilityHidden(true)
    }
    static func height(x: Double, phase t: Double) -> Double {
        let envelope = pow(max(0, sin(x * .pi)), 1.85)
        let a = 0.31 * sin(x * 15.6 - 2.65 * t - 0.2)
        let b = 0.13 * sin(x * 24.5 + 3.8 * t + 0.55)
        let c = 0.10 * sin(x * 8 - t * 4.7)
        return (a + b + c) * envelope
    }
}

struct Panel<Content: View>: View {
    @ViewBuilder let content: () -> Content
    var body: some View {
        VStack(spacing: 0, content: content)
            .background(.background, in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(Color.primary.opacity(0.095), lineWidth: 1))
    }
}

struct Preference<Content: View>: View {
    let title: String
    let symbol: String
    var hint: String?
    @ViewBuilder let content: () -> Content
    init(_ title: String, _ symbol: String, hint: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.symbol = symbol
        self.hint = hint
        self.content = content
    }
    var body: some View {
        HStack(spacing: 11) {
            Image(systemName: symbol).font(.system(size: 15, weight: .medium)).foregroundStyle(.secondary)
                .frame(width: 21).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.system(size: 13, weight: .medium))
                if let hint { Text(hint).foregroundStyle(.secondary).font(.callout).fixedSize(horizontal: false, vertical: true) }
            }
            Spacer(minLength: 8)
            content()
        }.padding(.horizontal, 18).padding(.vertical, hint == nil ? 12 : 15).frame(minHeight: 49)
    }
}

struct MenuLabel: View {
    var value: String
    var body: some View {
        HStack(spacing: 8) {
            Text(value).lineLimit(1)
            Image(systemName: "chevron.up.chevron.down").font(.system(size: 10, weight: .semibold))
        }.foregroundStyle(.secondary)
    }
}

struct ChoiceMenu: View {
    let title: String
    let options: [(String, String)]
    @Binding var selected: String
    init(_ title: String, options: [(String, String)], selected: Binding<String>) {
        self.title = title
        self.options = options
        _selected = selected
    }
    var body: some View {
        Menu {
            Picker(title, selection: $selected) {
                ForEach(options, id: \.0) { entry in Text(entry.1).tag(entry.0) }
            }.pickerStyle(.inline).labelsHidden()
        } label: {
            MenuLabel(value: options.first { $0.0 == selected }?.1 ?? selected)
        }.buttonStyle(.plain).menuIndicator(.hidden).fixedSize().accessibilityLabel(title)
    }
}

enum Languages {
    static let common = [("auto", "自动检测"), ("zh", "中文"), ("en", "英语"), ("ja", "日语"),
                         ("ko", "韩语"), ("fr", "法语"), ("de", "德语"), ("es", "西班牙语")]
    static let input = common + [("ar", "阿拉伯语"), ("el", "希腊语"), ("it", "意大利语"), ("nl", "荷兰语"),
                                 ("pl", "波兰语"), ("pt", "葡萄牙语"), ("vi", "越南语")]
    static let voices = [("auto", "自动选择"), ("灵小柔", "灵小柔"), ("灵楷", "灵楷"), ("灵信远_高兴", "灵信远 · 高兴"),
                         ("US_Emma", "Emma · 美式英语"), ("UK_George", "George · 英式英语"),
                         ("UK_Charlotte", "Charlotte · 英式英语"), ("instruct", "自定义朗读指令")]
}

struct ModelChoice: View {
    @Environment(Studio.self) private var studio
    var kind: ToolKind
    var body: some View {
        let library = studio.models
        Preference(kind == .speech ? "合成模型" : "转录模型", "cpu") {
            if let selected = library.selected(kind) {
                Menu {
                    ForEach(library.installed(kind)) { spec in
                        Button { library.choose(spec) } label: {
                            if spec.id == selected.id { Label(spec.name, systemImage: "checkmark") }
                            else { Text(spec.name) }
                        }
                    }
                    Divider()
                    Button("管理模型…") { studio.page = .models }
                } label: {
                    MenuLabel(value: (kind == .speech ? "Ming 3.0" : "Cohere 2") + "  ·  " +
                              selected.name.replacingOccurrences(of: "Ming · ", with: ""))
                }.buttonStyle(.plain).menuIndicator(.hidden).fixedSize().accessibilityLabel("选择模型")
            } else {
                Button(library.current == nil ? "选择并下载…" : "查看下载") { studio.prepareModels() }.buttonStyle(.link)
            }
        }
    }
}

struct PrimaryAction: View {
    @Environment(Studio.self) private var studio
    var kind: ToolKind
    var body: some View {
        if let job = studio.job {
            HStack {
                ProgressView().controlSize(.small)
                Text(job.cancelling ? "正在取消" : job.sourceProjectID != nil ? "正在重新转录" :
                     job.kind == .speech ? "正在合成" : "正在转录")
                if job.count > 1 { Text("\(job.index)/\(job.count)").monospacedDigit() }
                TimelineView(.periodic(from: job.started, by: 1)) { context in
                    Text(Format.time(context.date.timeIntervalSince(job.started)))
                        .monospacedDigit().foregroundStyle(.secondary)
                }
                Button("取消") { studio.stop() }.disabled(job.cancelling)
            }
        } else if studio.models.selected(kind) == nil {
            if let id = studio.models.current, let model = ModelSpec.all.first(where: { $0.id == id }) {
                let library = studio.models
                ProgressView(value: Double(min(library.completedBytes, model.bytes)), total: Double(model.bytes))
                    .frame(width: 100).help(library.message)
                Button("查看下载") { studio.page = .models }
            } else {
                Button("准备模型…") { studio.prepareModels() }
                    .buttonStyle(.borderedProminent).controlSize(.large)
            }
        } else {
            Button {
                studio.start()
            } label: {
                Label(kind == .speech ? "生成语音" : "开始转录", systemImage: kind == .speech ? "speaker.wave.2.fill" : "waveform")
                    .padding(.horizontal, 6)
            }.buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(!studio.ready).help("⌘ Return")
        }
    }
}

@MainActor @Observable
final class Playback {
    var duration: Double = 0
    var position: Double = 0
    var playing = false
    var unavailable = false
    var levels: [Double] = []
    @ObservationIgnored private var player: AVPlayer?
    @ObservationIgnored private var observer: Any?
    @ObservationIgnored private var loading: Task<Void, Never>?
    func load(_ url: URL) {
        stop()
        duration = 0
        position = 0
        levels = []
        unavailable = !Locations.exists(url)
        guard !unavailable else { return }
        let asset = AVURLAsset(url: url)
        let current = AVPlayer(playerItem: AVPlayerItem(asset: asset))
        player = current
        observer = current.addPeriodicTimeObserver(forInterval: CMTime(seconds: 0.1, preferredTimescale: 600),
                                                   queue: .main) { [weak self, weak current] time in
            MainActor.assumeIsolated {
                guard let self, let current, time.seconds.isFinite else { return }
                self.position = time.seconds
                if self.duration > 0 && self.position >= self.duration - 0.02 && current.rate == 0 { self.playing = false }
                if current.currentItem?.status == .failed { self.unavailable = true; self.playing = false }
            }
        }
        loading = Task {
            guard let seconds = try? await asset.load(.duration).seconds, seconds.isFinite, seconds > 0 else {
                if !Task.isCancelled { unavailable = true }
                return
            }
            guard !Task.isCancelled else { return }
            duration = seconds
            let levels = await Self.analyze(url, seconds: seconds)
            if !Task.isCancelled { self.levels = levels }
        }
    }

    func stop() {
        loading?.cancel()
        loading = nil
        player?.pause()
        if let observer { player?.removeTimeObserver(observer) }
        observer = nil
        player = nil
        playing = false
    }
    func toggle() {
        guard let player, !unavailable else { return }
        if playing { player.pause() }
        else {
            if position >= duration - 0.05 { seek(0) }
            player.play()
        }
        playing.toggle()
    }
    func seek(_ time: Double, play: Bool = false) {
        guard time.isFinite, duration > 0 else { return }
        position = min(duration, max(0, time))
        player?.seek(to: CMTime(seconds: position, preferredTimescale: 48000),
                     toleranceBefore: .zero, toleranceAfter: .zero)
        if play && !playing { toggle() }
    }
    nonisolated static func analyze(_ url: URL, seconds: Double) async -> [Double] {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .audio).first,
              let reader = try? AVAssetReader(asset: asset) else { return [] }
        let format: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM,
                                     AVSampleRateKey: 12000, AVNumberOfChannelsKey: 1,
                                     AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false,
                                     AVLinearPCMIsBigEndianKey: false]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: format)
        guard reader.canAdd(output) else { return [] }
        reader.add(output)
        guard reader.startReading() else { return [] }
        var bars = [Double](repeating: 0, count: 210)
        let width = max(1, Int(seconds * 12000 / Double(bars.count)))
        var offset = 0
        while !Task.isCancelled, let sample = output.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(sample) else { continue }
            var data: UnsafeMutablePointer<Int8>?
            var size = 0
            guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: &size,
                                              totalLengthOut: nil, dataPointerOut: &data) == noErr,
                  let data else { continue }
            let buffer = UnsafeRawPointer(data).assumingMemoryBound(to: Int16.self)
            for n in stride(from: 0, to: size / 2, by: max(1, width / 480)) {
                let index = min(bars.count - 1, (offset + n) / width)
                bars[index] = max(bars[index], abs(Double(buffer[n])))
            }
            offset += size / 2
        }
        reader.cancelReading()
        let peak = max(1, bars.max() ?? 0)
        return bars.map { pow($0 / peak, 0.64) }
    }
}

struct PlayerBar: View {
    let url: URL
    var player: Playback
    var body: some View {
        HStack(spacing: 14) {
            Button { player.toggle() } label: {
                Image(systemName: player.playing ? "pause.fill" : "play.fill")
                    .font(.system(size: 14)).frame(width: 36, height: 36)
                    .background(Color.accentColor, in: Circle()).foregroundStyle(.white)
            }.buttonStyle(.plain).disabled(player.unavailable || player.duration == 0)
                .accessibilityLabel(player.playing ? "暂停" : "播放")
            if player.unavailable {
                Text("无法预览，原文件可能已移动或格式不受支持。").foregroundStyle(.secondary)
                Spacer()
            } else {
                Text(Format.time(player.position)).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                GeometryReader { geo in
                    let pct = player.position / max(0.01, player.duration)
                    let levels = player.levels
                    Canvas { context, size in
                        let n = min(Int(size.width / 3.5), levels.count)
                        guard n > 0 else {
                            context.fill(Path(CGRect(x: 0, y: size.height / 2 - 1.5, width: size.width, height: 3)), with: .color(.secondary.opacity(0.3)))
                            return
                        }
                        let step = size.width / CGFloat(n)
                        for i in 0..<n {
                            let h = max(3, levels[i * levels.count / n] * size.height)
                            let rect = CGRect(x: CGFloat(i) * step, y: (size.height - h) / 2, width: max(2, step - 1.4), height: h)
                            let color = Double(i) / Double(n) < pct ? Color.accentColor : Color.secondary.opacity(0.40)
                            context.fill(Path(roundedRect: rect, cornerRadius: 1.4), with: .color(color))
                        }
                    }.contentShape(Rectangle())
                        .gesture(DragGesture(minimumDistance: 0).onChanged { value in
                            player.seek(value.location.x / max(1, geo.size.width) * player.duration)
                        })
                        .accessibilityElement().accessibilityLabel("播放位置").accessibilityValue(Format.time(player.position))
                        .accessibilityAdjustableAction { direction in player.seek(player.position + (direction == .increment ? 5 : -5)) }
                }.frame(height: 37)
                Text(Format.time(player.duration)).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
        }.padding(.vertical, 13).padding(.horizontal, 16)
            .task(id: url) { player.load(url) }
            .onDisappear { player.stop() }
    }
}
