import AppKit
import SwiftUI

struct SetupSheet: View {
    @Environment(Studio.self) private var studio
    @State private var asr = "full"
    @State private var speech = "q8"
    @State private var includeASR = true
    @State private var includeSpeech = true

    private var choices: [ModelSpec] {
        ModelSpec.all.filter { (includeASR && $0.id == asr) || (includeSpeech && $0.id == speech) }
    }

    private var estimatedDownload: Int64 {
        choices.reduce(0) { total, spec in
            total + spec.files.reduce(0) { $0 + (Weights.candidates(spec, $1).isEmpty ? $1.size : 0) }
        }
    }

    private func option(_ kind: ToolKind, include: Binding<Bool>, selection: Binding<String>) -> some View {
        HStack(spacing: 12) {
            Toggle("", isOn: include).labelsHidden().toggleStyle(.checkbox).accessibilityLabel(kind.title)
            VStack(alignment: .leading, spacing: 4) {
                Text(kind.title).font(.headline)
                Text(kind.family).font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
            let list = ModelSpec.all.filter { $0.kind == kind && !$0.experimental }
            Picker(kind.title, selection: selection) {
                ForEach(list) { item in Text(item.name + "  ·  " + item.size).tag(item.id) }
            }.labelsHidden().fixedSize(horizontal: false, vertical: true).frame(width: 200, alignment: .trailing)
                .disabled(!include.wrappedValue)
        }.padding(.horizontal, 17).padding(.vertical, 15)
    }

    var body: some View {
        VStack(spacing: 16) {
            WaveArt().frame(width: 246, height: 75).padding(.top, 3)
            Text("准备本地语音模型").font(.system(size: 23, weight: .semibold))
            Text("选择要使用的功能。模型只需下载一次，之后可离线使用。")
                .foregroundStyle(.secondary).multilineTextAlignment(.center)
            Panel {
                option(.transcribe, include: $includeASR, selection: $asr)
                Divider().padding(.leading, 44)
                option(.speech, include: $includeSpeech, selection: $speech)
            }.padding(.top, 5)
            HStack {
                Text("下载源").foregroundStyle(.secondary)
                SourceChoice()
                Spacer()
                Text("预计下载 " + Format.size(estimatedDownload) + "  ·  占用 " + Format.size(choices.reduce(0) { $0 + $1.bytes }))
                    .monospacedDigit().foregroundStyle(.secondary)
            }.font(.callout)
            Text("优先校验并复用本机文件，缺失或校验失败的文件会重新下载。可随时在模型库更改选择。")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack {
                Button("稍后设置") { finish(false) }.keyboardShortcut(.cancelAction)
                Spacer()
                Button(estimatedDownload > 0 ? "下载并继续" : "准备并继续") { finish(true) }.keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent).disabled(choices.isEmpty)
            }.controlSize(.large).padding(.top, 9)
        }.padding(30).frame(width: 510).interactiveDismissDisabled()
    }
    private func finish(_ install: Bool) {
        UserDefaults.standard.set(true, forKey: "didSetup")
        studio.showingSetup = false
        if install {
            studio.page = .models
            choices.forEach { studio.models.choose($0) }
            studio.models.begin(choices)
        }
    }
}

struct SourceChoice: View {
    @Environment(Studio.self) private var studio
    var body: some View {
        @Bindable var library = studio.models
        ChoiceMenu("下载源", options: [("hf-mirror.com", "HF Mirror"), ("huggingface.co", "Hugging Face")],
                   selected: $library.source).disabled(library.current != nil)
    }
}

struct ModelRow: View {
    @Environment(Studio.self) private var studio
    let model: ModelSpec
    var body: some View {
        let library = studio.models
        let installed = library.available.contains(model.id)
        let usingModel = library.selected(model.kind)?.id == model.id
        let partial = library.partial[model.id] ?? 0
        let broken = library.damaged.contains(model.id)
        let transferring = library.current == model.id
        let queued = !transferring && library.waiting.contains(model.id)
        HStack(spacing: 12) {
            Image(systemName: usingModel ? "checkmark.circle.fill" : "shippingbox")
                .font(.system(size: 19, weight: .medium))
                .foregroundStyle(usingModel ? Color.accentColor : Color.secondary)
                .frame(width: 27).accessibilityLabel(usingModel ? "已选用" : model.name)
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 8) {
                    Text(model.name).font(.system(size: 14, weight: .semibold))
                    Text(model.size).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    if model.experimental {
                        Text("实验").font(.caption).foregroundStyle(.orange)
                            .padding(.horizontal, 6).padding(.vertical, 1).background(.orange.opacity(0.10), in: Capsule())
                    }
                    if library.verified.contains(model.id) {
                        Label("已校验", systemImage: "checkmark.shield").font(.caption).foregroundStyle(.green)
                    }
                }
                if transferring {
                    ProgressView(value: Double(library.completedBytes), total: Double(model.bytes)).controlSize(.small)
                    HStack(spacing: 7) {
                        Text(library.message).lineLimit(1)
                        Spacer()
                        Text(Format.size(library.completedBytes) + " / " + model.size).monospacedDigit()
                    }.foregroundStyle(.secondary).font(.caption)
                } else if !queued && broken {
                    Text("文件缺失或校验失败，修复后即可使用").font(.callout).foregroundStyle(.orange)
                } else if !queued && partial > 0 {
                    Text("已保留 " + Format.size(partial) + "，可以继续下载").font(.callout).foregroundStyle(.secondary)
                } else {
                    Text(queued ? "等待下载" : model.subtitle).font(.callout).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 2)
            if transferring {
                Button("取消") { library.cancel() }
            } else if installed {
                if usingModel {
                    Text("已选用").font(.callout).foregroundStyle(.secondary)
                } else { Button("使用") { library.choose(model) } }
            } else if !queued {
                Button { library.begin([model]) } label: {
                    Label(broken ? "修复" : (partial > 0 ? "继续下载" : "下载"), systemImage: "arrow.down.circle")
                }.disabled(library.current != nil || studio.inUse(model))
            }
            Menu {
                if installed {
                    Button("在访达中显示") { NSWorkspace.shared.activateFileViewerSelecting([model.input]) }
                    Button("校验文件") { library.begin([model], .verify) }.disabled(library.current != nil)
                } else {
                    Button("从本机导入…") { library.importModel(model) }.disabled(library.current != nil || studio.inUse(model))
                }
                Link("查看模型来源", destination: model.sourceURL)
                if installed || broken || partial > 0 {
                    Divider()
                    Button("移到废纸篓…", role: .destructive) { library.askRemove = model }
                        .disabled(studio.inUse(model) || library.current != nil)
                }
            } label: { Image(systemName: "ellipsis.circle").font(.system(size: 16)) }
                .menuIndicator(.hidden).buttonStyle(.plain).foregroundStyle(.secondary)
                .accessibilityLabel("\(model.name) 的更多操作")
        }.padding(.vertical, 15).padding(.horizontal, 17)
    }
}

struct ModelsPage: View {
    @Environment(Studio.self) private var studio
    @State private var expanded = false
    var body: some View {
        let library = studio.models
        let installed = ModelSpec.all.filter { library.available.contains($0.id) }
        let total = installed.reduce(Int64(0)) { $0 + $1.bytes }
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                HStack {
                    Label("已安装 \(installed.count) 个模型", systemImage: "internaldrive")
                        .font(.system(size: 14, weight: .medium))
                    Text(Format.size(total)).foregroundStyle(.secondary).monospacedDigit()
                    Spacer()
                    Button("打开文件夹") {
                        do {
                            try Locations.mkdir(Locations.models)
                            NSWorkspace.shared.open(Locations.models)
                        } catch { studio.alert = error.localizedDescription }
                    }
                }
                ForEach(ToolKind.allCases) { kind in
                    VStack(alignment: .leading, spacing: 9) {
                        HStack {
                            Text(kind.title).font(.headline)
                            Text(kind.family).font(.callout).foregroundStyle(.secondary)
                            Spacer()
                            if library.selected(kind) != nil {
                                Button(kind == .speech ? "去合成" : "去转录") {
                                    studio.page = kind == .speech ? .speech : .transcribe
                                }.buttonStyle(.link)
                            }
                        }.padding(.horizontal, 3)
                        Panel {
                            let group = ModelSpec.all.filter {
                                $0.kind == kind && (!$0.experimental || expanded || library.available.contains($0.id)
                                    || library.waiting.contains($0.id))
                            }
                            ForEach(group) { model in
                                if model.id != group.first?.id { Divider().padding(.leading, 55) }
                                ModelRow(model: model)
                            }
                            if kind == .transcribe && ModelSpec.all.contains(where: { $0.experimental && !library.available.contains($0.id) }) {
                                Divider().padding(.leading, 55)
                                Button {
                                    withAnimation(.easeInOut(duration: 0.18)) { expanded.toggle() }
                                } label: {
                                    HStack(spacing: 9) {
                                        Image(systemName: "chevron.right").font(.system(size: 10, weight: .semibold))
                                            .rotationEffect(.degrees(expanded ? 90 : 0))
                                        Text(expanded ? "收起实验版本" : "更多量化版本").font(.callout)
                                        Spacer()
                                    }.contentShape(Rectangle()).padding(.vertical, 11).padding(.leading, 25)
                                }.buttonStyle(.plain).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
                Panel {
                    Preference("下载源", "arrow.down.circle", hint: library.source == "hf-mirror.com" ? "镜像不可用时尝试 Hugging Face" : nil) { SourceChoice() }
                    Divider().padding(.leading, 50)
                    Preference("长录音使用神经网络引擎", "cpu", hint: "Full 模型可并行使用 ANE 和 GPU。首次构建需要 uv 和 Xcode，准备期间使用 GPU。") {
                        @Bindable var app = studio
                        Toggle("使用 ANE", isOn: $app.useANE).labelsHidden().toggleStyle(.switch)
                    }
                }
            }.padding(.horizontal, 30).padding(.vertical, 24).frame(maxWidth: 880).frame(maxWidth: .infinity)
        }.onAppear { library.refresh() }
    }
}

struct ServicePage: View {
    @Environment(Studio.self) private var studio
    private var statusColor: Color {
        switch studio.service.state {
        case .ready: .green
        case .starting, .stopping: .orange
        case .stopped: .secondary
        case .failed: .red
        }
    }
    var body: some View {
        @Bindable var server = studio.service
        let library = studio.models
        let valid = server.config(library, studio.pace, studio.useANE)
        let address = server.active?.base ?? "http://\(server.host):\(server.port)"
        let canStart = valid != nil && studio.job == nil
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                Panel {
                    HStack(spacing: 15) {
                        Image(systemName: "server.rack").font(.system(size: 24, weight: .medium))
                            .foregroundStyle(Color.accentColor).frame(width: 49, height: 49)
                            .background(Color.accentColor.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
                        VStack(alignment: .leading, spacing: 6) {
                            Text("PaceAPI").font(.title2.weight(.semibold))
                            HStack(spacing: 6) {
                                Circle().fill(statusColor).frame(width: 7, height: 7)
                                Text(server.state.rawValue)
                                if server.ready { Text(server.busy ? "· 正在处理请求" : (server.loaded ? "· 两个引擎已就绪" : "· 等待引擎")) }
                            }.foregroundStyle(.secondary).font(.callout)
                        }
                        Spacer()
                        if server.state == .starting || server.state == .stopping { ProgressView().controlSize(.small) }
                        if server.isActive {
                            Button(server.state == .starting ? "取消启动" : "停止服务") { server.stop() }
                                .controlSize(.large).disabled(server.state == .stopping)
                        } else {
                            Button { server.start(library, studio.pace, studio.useANE) } label: {
                                Label("启动服务", systemImage: "play.fill")
                            }.buttonStyle(.borderedProminent).controlSize(.large).disabled(!canStart)
                        }
                    }.padding(20)
                }
                if let error = server.error { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.red).textSelection(.enabled) }
                if library.selected(.transcribe) == nil || library.selected(.speech) == nil {
                    HStack {
                        Label("启动前需各准备一个转录和合成模型。", systemImage: "shippingbox")
                        Spacer()
                        Button("打开模型库") { studio.page = .models }
                    }
                } else if server.restartPending {
                    HStack {
                        Label("当前请求完成后将重启服务。", systemImage: "clock").foregroundStyle(.secondary)
                        Spacer()
                        Button("取消重启") { server.cancelRestart() }
                    }
                } else if let active = server.active, active != valid {
                    HStack {
                        Text("资源或模型选择已更改，重启服务后生效。").foregroundStyle(.secondary)
                        Spacer()
                        Button(server.busy ? "空闲后重启" : "重新启动") {
                            server.restart(library, studio.pace, studio.useANE)
                        }.disabled(!server.ready || !canStart)
                    }
                }
                VStack(alignment: .leading, spacing: 9) {
                    Text("网络").font(.headline).padding(.leading, 3)
                    Panel {
                        Preference("监听地址", "network") {
                            if let running = server.active {
                                Text((running.host == "127.0.0.1" ? "仅本机 · " : "局域网 · ") + running.host)
                                    .foregroundStyle(.secondary).textSelection(.enabled)
                            } else {
                                ChoiceMenu("监听地址", options: server.addresses.map { host in
                                    (host, host == "127.0.0.1" ? "仅本机 · 127.0.0.1" : "局域网 · \(host)")
                                }, selected: $server.host)
                            }
                        }
                        Divider().padding(.leading, 50)
                        Preference("端口", "number") {
                            if !server.validPort { Text("请输入 1 到 65535").foregroundStyle(.red) }
                            if let running = server.active {
                                Text(String(running.port)).monospacedDigit().foregroundStyle(.secondary).textSelection(.enabled)
                            } else {
                                TextField("8765", text: $server.port).textFieldStyle(.roundedBorder)
                                    .frame(width: 88).multilineTextAlignment(.trailing)
                            }
                        }
                    }
                    if server.host != "127.0.0.1" {
                        Label("局域网使用明文 HTTP。仅在可信网络开启，请勿映射到公网。", systemImage: "exclamationmark.triangle")
                            .font(.callout).foregroundStyle(.orange)
                    }
                }
                VStack(alignment: .leading, spacing: 9) {
                    Text("连接").font(.headline).padding(.leading, 3)
                    Panel {
                        Preference("API 地址", "link") {
                            Text(address + "/v1").font(.system(.callout, design: .monospaced)).foregroundStyle(.secondary).textSelection(.enabled)
                            Button { studio.copy(address + "/v1", label: "已拷贝 API 地址") } label: { Image(systemName: "doc.on.doc") }
                                .disabled(!server.validPort).help("拷贝 API 地址")
                        }
                        Divider().padding(.leading, 50)
                        Preference("访问密钥", "key") {
                            if server.ready {
                                Text("••••••••••••").foregroundStyle(.secondary)
                                Button("拷贝密钥") {
                                    do {
                                        let key = try String(contentsOf: Locations.key, encoding: .utf8)
                                        studio.copy(key.trimmingCharacters(in: .whitespacesAndNewlines), label: "已拷贝访问密钥", secret: true)
                                    } catch { studio.alert = error.localizedDescription }
                                }
                            } else { Text("启动服务后可拷贝").foregroundStyle(.secondary) }
                        }
                        Divider().padding(.leading, 50)
                        Preference("运行配置", "gauge.with.dots.needle.50percent") {
                            let config = server.active ?? valid
                            let names = [config?.asrID, config?.ttsID].compactMap { id in ModelSpec.all.first { $0.id == id }?.name }
                            Text((names + [(config?.pace ?? studio.pace).title]).joined(separator: "  ·  "))
                                .foregroundStyle(.secondary).lineLimit(1)
                        }
                    }
                    Text("服务提供 OpenAI 兼容接口。关闭窗口后继续运行，退出 SiliconPace 时停止。")
                        .font(.callout).foregroundStyle(.secondary).padding(.leading, 3)
                }
                HStack {
                    Button("查看日志") { NSWorkspace.shared.open(server.log) }.disabled(!Locations.exists(server.log))
                    Spacer()
                    Button {
                        if let url = URL(string: address) { NSWorkspace.shared.open(url) }
                    } label: { Label("打开网页工作台", systemImage: "arrow.up.right.square") }.disabled(!server.ready)
                }
            }.padding(30).frame(maxWidth: 880).frame(maxWidth: .infinity)
        }.onAppear { if !server.isActive { server.addresses = LocalService.localAddresses() } }
    }
}
