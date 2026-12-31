import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct TransferPrompt: View {
    let title: String
    let caption: String
    @Environment(\.colorScheme) private var colorScheme
    @Environment(Studio.self) private var studio
    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 5)
            WaveArt().frame(maxWidth: 440, minHeight: 76, maxHeight: 154)
                .padding(.horizontal, 26).padding(.bottom, 15)
            Text(title).font(.system(size: 22, weight: .semibold)).padding(.bottom, 8)
            Text(caption).font(.system(size: 13)).foregroundStyle(.secondary)
            Button { studio.openFiles(text: false) } label: {
                Label("选择文件…", systemImage: "folder").padding(.horizontal, 9)
            }.buttonStyle(.borderedProminent).controlSize(.large).padding(.top, 24).help("选择音频或视频文件 (⌘O)")
            Spacer(minLength: 30)
        }
        .frame(maxWidth: .infinity, minHeight: 286, maxHeight: .infinity)
        .background {
            RoundedRectangle(cornerRadius: 22)
                .fill(LinearGradient(colors: [Color.ocean.opacity(colorScheme == .dark ? 0.09 : 0.045),
                    Color.indigo.opacity(0.025)], startPoint: .top, endPoint: .bottom))
        }
        .overlay {
            RoundedRectangle(cornerRadius: 22)
                .strokeBorder(Color.accentColor.opacity(0.30), style: StrokeStyle(lineWidth: 1.25, dash: [6, 5]))
        }
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { studio.openFiles(text: false) }
    }
}

struct TranscribeWorkspace: View {
    @Environment(Studio.self) private var studio
    @State private var player = Playback()
    @State private var focus: URL?
    var body: some View {
        @Bindable var app = studio
        VStack(spacing: 20) {
            if app.files.isEmpty {
                TransferPrompt(title: "将音频或视频拖到这里", caption: "支持 WAV、MP3、M4A、MP4 等格式，可一次添加多个文件")
            } else {
                Panel {
                    HStack {
                        Text("待转录").font(.headline)
                        Text("\(app.files.count) 个文件").foregroundStyle(.secondary)
                        Spacer()
                        Button { app.openFiles(text: false) } label: { Label("添加文件", systemImage: "plus") }
                            .disabled(app.job?.kind == .transcribe)
                    }.padding(.horizontal, 18).padding(.vertical, 15)
                    Divider()
                    ScrollView {
                        LazyVStack(spacing: 4) {
                            ForEach(app.files) { file in
                                let playing = file.url == (focus ?? app.files.first?.url)
                                HStack(spacing: 13) {
                                    Image(systemName: "waveform").font(.system(size: 18, weight: .medium))
                                        .foregroundStyle(Color.accentColor)
                                        .frame(width: 34, height: 34)
                                        .background(Color.accentColor.opacity(0.1), in: RoundedRectangle(cornerRadius: 9))
                                    VStack(alignment: .leading, spacing: 4) {
                                        Text(file.url.lastPathComponent).font(.system(size: 14, weight: .medium))
                                            .lineLimit(1).truncationMode(.middle)
                                        HStack(spacing: 7) {
                                            if file.duration > 0 { Text(Format.time(file.duration)) }
                                            Text(file.url.pathExtension.uppercased())
                                        }.font(.callout).foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    if app.job?.kind == .transcribe && app.job?.sourceProjectID == nil && app.files.first == file { ProgressView().controlSize(.small) }
                                    Button {
                                        if focus == file.url { focus = nil }
                                        app.files.removeAll { $0.id == file.id }
                                    } label: {
                                        Image(systemName: "xmark.circle.fill").font(.system(size: 16)).foregroundStyle(.tertiary)
                                    }.buttonStyle(.plain).help("从列表移除").disabled(app.job?.kind == .transcribe)
                                }.padding(11)
                                    .background(playing ? Color.accentColor.opacity(0.075) : .clear, in: RoundedRectangle(cornerRadius: 10))
                                    .contentShape(Rectangle()).onTapGesture { focus = file.url }
                            }
                        }.padding(9)
                    }
                    if let file = app.files.first(where: { $0.url == focus }) ?? app.files.first {
                        Divider()
                        PlayerBar(url: file.url, player: player)
                    }
                }
                .onChange(of: app.files) { _, new in if !new.contains(where: { $0.url == focus }) { focus = nil } }
            }
            Panel {
                Preference("识别语言", "globe") {
                    ChoiceMenu("识别语言", options: Languages.input, selected: $app.asrLanguage)
                }
                Divider().padding(.leading, 50)
                ModelChoice(kind: .transcribe)
                if !app.files.isEmpty {
                    Divider().padding(.leading, 50)
                    TranscriptStyle(clean: $app.clean)
                }
            }.disabled(app.job?.kind == .transcribe)
            if !app.files.isEmpty {
                HStack {
                    Button("清空列表") { app.files = [] }.disabled(app.job?.kind == .transcribe)
                    Spacer()
                    PrimaryAction(kind: .transcribe)
                }
            } else if app.job?.sourceProjectID != nil {
                PrimaryAction(kind: .transcribe)
            }
        }
    }
}

// Keep NSTextView's selection, undo stack, dictation and text drag insertion.
// File URLs take the same import path as a drop outside the editor.
private final class DraftTextView: NSTextView {
    var receiveFiles: ([URL]) -> Void = { _ in }
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if sender.draggingPasteboard.types?.contains(.fileURL) == true { return .copy }
        return super.draggingEntered(sender)
    }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        if let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self],
                options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty {
            receiveFiles(urls)
            return true
        }
        return super.performDragOperation(sender)
    }
}

struct DraftEditor: NSViewRepresentable {
    @Binding var text: String
    let receive: ([URL]) -> Void
    final class Coordinator: NSObject, NSTextViewDelegate {
        var value: Binding<String>
        init(_ value: Binding<String>) { self.value = value }
        func textDidChange(_ note: Notification) {
            if let view = note.object as? NSTextView { value.wrappedValue = view.string }
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator($text) }
    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        let view = DraftTextView()
        view.isRichText = false
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticDashSubstitutionEnabled = false
        view.isContinuousSpellCheckingEnabled = false
        view.isHorizontallyResizable = false
        view.isVerticallyResizable = true
        view.autoresizingMask = [.width]
        view.textContainer?.widthTracksTextView = true
        view.textContainer?.containerSize = NSSize(width: 0, height: CGFloat.greatestFiniteMagnitude)
        view.minSize = .zero
        view.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        view.font = .systemFont(ofSize: 17)
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 6
        view.defaultParagraphStyle = style
        view.textContainerInset = NSSize(width: 15, height: 13)
        view.drawsBackground = false
        view.allowsUndo = true
        view.delegate = context.coordinator
        view.receiveFiles = receive
        view.setAccessibilityLabel("朗读文稿")
        scroll.documentView = view
        view.registerForDraggedTypes(Array(Set(view.registeredDraggedTypes + [.fileURL, .string])))
        return scroll
    }
    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let view = scroll.documentView as? DraftTextView else { return }
        if view.string != text {
            view.string = text
            view.setSelectedRange(NSRange(location: (text as NSString).length, length: 0))
            view.undoManager?.removeAllActions(withTarget: view)
        }
    }
}

struct SpeechWorkspace: View {
    @Environment(Studio.self) private var studio
    @State private var player = Playback()
    var body: some View {
        @Bindable var app = studio
        VStack(spacing: 17) {
            Panel {
                HStack(spacing: 15) {
                    Text("朗读文稿").font(.headline)
                    Spacer()
                    Button {
                        if let text = NSPasteboard.general.string(forType: .string) { app.append(text) }
                        else { app.notice("剪贴板里没有文字") }
                    } label: { Label("粘贴", systemImage: "doc.on.clipboard") }
                    Button { app.openFiles(text: true) } label: { Label("导入文稿…", systemImage: "doc.badge.plus") }
                }.buttonStyle(.borderless).padding(.horizontal, 18).padding(.vertical, 14)
                Divider()
                DraftEditor(text: $app.draft, receive: { app.receive($0) })
                    .overlay(alignment: .topLeading) {
                        if app.draft.isEmpty {
                            Text("在这里输入或拖入文字，也可以导入文稿…")
                                .font(.system(size: 16)).foregroundStyle(.secondary.opacity(0.83)).padding(.top, 15)
                                .padding(.horizontal, 20).allowsHitTesting(false)
                        }
                    }.frame(minHeight: 92, maxHeight: .infinity)
                HStack(spacing: 10) {
                    Text("\(app.draft.count) 字").monospacedDigit().foregroundStyle(.secondary)
                    Spacer()
                    if !app.draft.isEmpty { Button("清空") { app.newProject() }.buttonStyle(.link) }
                }.font(.callout).padding(.horizontal, 18).padding(.bottom, 12)
            }
            if let last = app.recentSpeech {
                Panel {
                    HStack(spacing: 0) {
                        PlayerBar(url: last.output, player: player)
                        Button { app.receive([last.output]) } label: {
                            Image(systemName: "waveform").frame(width: 19, height: 16)
                        }.help("将这段语音送去转录").accessibilityLabel("转录这段语音").padding(.trailing, 9)
                        Button { app.export(last) } label: { Label("导出 WAV", systemImage: "square.and.arrow.up") }
                            .padding(.trailing, 16)
                    }
                }
            }
            Panel {
                Preference("朗读音色", "person.wave.2") {
                    ChoiceMenu("音色", options: Languages.voices, selected: $app.voice)
                }
                if app.voice == "instruct" {
                    TextField("例如，用温暖、松弛的声音慢慢朗读", text: $app.instruction)
                        .textFieldStyle(.roundedBorder).padding(.leading, 49).padding(.trailing, 18).padding(.bottom, 12)
                }
                Divider().padding(.leading, 50)
                Preference("语言", "globe") {
                    ChoiceMenu("语言", options: Languages.common, selected: $app.spokenLanguage)
                }
                Divider().padding(.leading, 50)
                ModelChoice(kind: .speech)
            }.disabled(app.job?.kind == .speech)
            HStack {
                if let last = app.recentSpeech {
                    Label((app.speechSettingsChanged ? "上次生成" : "已生成") + " · " + (last.voice ?? "朗读指令") + " · " + last.model,
                          systemImage: app.speechSettingsChanged ? "clock.arrow.circlepath" : "checkmark.circle")
                        .font(.callout).foregroundStyle(.secondary).lineLimit(1)
                } else {
                    Text("支持 TXT、Markdown 和 RTF").font(.callout).foregroundStyle(.secondary)
                }
                Spacer()
                PrimaryAction(kind: .speech)
            }
        }
    }
}

private struct TranscriptStyle: View {
    @Binding var clean: Bool
    var body: some View {
        Preference("转录风格", "text.alignleft") {
            Picker("转录风格", selection: $clean) {
                Text("逐字转录").tag(false)
                Text("整理口语").tag(true)
            }.pickerStyle(.segmented).labelsHidden().frame(width: 169)
        }
    }
}

struct RetranscribeSheet: View {
    @Environment(Studio.self) private var studio
    let item: Project
    @State private var modelID: String?
    @State private var pace: Pace
    @State private var language: String
    @State private var clean: Bool

    init(item: Project) {
        self.item = item
        _modelID = State(initialValue: item.resolvedModelID())
        _pace = State(initialValue: item.pace)
        _language = State(initialValue: item.language)
        _clean = State(initialValue: item.inferredClean())
    }

    private func manageModels() {
        studio.retranscribing = nil
        studio.page = .models
    }

    var body: some View {
        let installed = studio.models.installed(.transcribe)
        let model = installed.first { $0.id == modelID } ?? studio.models.selected(.transcribe) ?? installed.first
        VStack(alignment: .leading, spacing: 16) {
            Text("重新转录").font(.title.weight(.semibold))
            VStack(alignment: .leading, spacing: 5) {
                Text(item.title).font(.headline).lineLimit(1).truncationMode(.middle).help(item.title)
                Text("上次：\(item.model) · \(item.pace.title) · \(item.elapsed, specifier: "%.1f") 秒")
                    .foregroundStyle(.secondary)
            }
            Panel {
                Preference("转录模型", "cpu") {
                    if let model {
                        Menu {
                            ForEach(installed) { spec in
                                Button { modelID = spec.id } label: {
                                    if spec.id == model.id { Label(spec.name, systemImage: "checkmark") }
                                    else { Text(spec.name) }
                                }
                            }
                            Divider()
                            Button("管理模型…", action: manageModels)
                        } label: {
                            MenuLabel(value: model.name)
                        }.buttonStyle(.plain).menuIndicator(.hidden).fixedSize().accessibilityLabel("转录模型")
                    } else {
                        Button("前往模型库安装…", action: manageModels).buttonStyle(.link)
                    }
                }
                Divider().padding(.leading, 50)
                Preference("资源档位", "gauge.with.dots.needle.50percent", hint: pace.detail) {
                    Picker("资源档位", selection: $pace) {
                        ForEach(Pace.allCases) { Text($0.title).tag($0) }
                    }.pickerStyle(.segmented).labelsHidden().frame(width: 169)
                }
                Divider().padding(.leading, 50)
                Preference("识别语言", "globe") {
                    ChoiceMenu("识别语言", options: Languages.input, selected: $language)
                }
                Divider().padding(.leading, 50)
                TranscriptStyle(clean: $clean)
            }
            Text("将保留原有记录并生成新的转录项目，不影响当前工作台设置。")
                .font(.callout).foregroundStyle(.secondary)
            HStack {
                Spacer()
                Button("取消") { studio.retranscribing = nil }.keyboardShortcut(.cancelAction)
                Button("开始重新转录") {
                    if let model { studio.retranscribe(item, model: model, pace: pace, language: language, clean: clean) }
                }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                    .disabled(model == nil || studio.job != nil || !item.hasSource)
            }.controlSize(.large)
        }.padding(24).frame(width: 512)
    }
}

struct ProjectView: View {
    @Environment(Studio.self) private var studio
    let item: Project
    @State private var text = ""
    @State private var benchmark: RunBenchmark?
    @State private var rows = [Segment]()
    @State private var segmented = false
    @State private var player = Playback()
    var body: some View {
        VStack(spacing: 16) {
            Panel {
                HStack(spacing: 10) {
                    Image(systemName: item.kind.symbol).foregroundStyle(.tint).font(.title3)
                    Text(item.kind.title).font(.headline)
                    Text("·").foregroundStyle(.secondary)
                    Text(item.model).foregroundStyle(.secondary)
                    Spacer()
                    if studio.job?.sourceProjectID == item.id {
                        PrimaryAction(kind: .transcribe)
                    } else {
                        HStack(spacing: 6) {
                            Text(item.pace.title)
                            if item.kind == .transcribe {
                                Text((item.aneJobs ?? 0) > 0 ? "· ANE + GPU" : "· GPU")
                            }
                            if benchmark == nil { Text("· \(item.elapsed, specifier: "%.1f") 秒") }
                        }.font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }.padding(.horizontal, 18).padding(.vertical, 13)
                if let file = item.audio {
                    Divider()
                    PlayerBar(url: file, player: player)
                }
                if let benchmark {
                    Divider()
                    BenchmarkView(item: item, run: benchmark)
                }
            }
            Panel {
                HStack {
                    Text(item.kind == .speech ? "朗读文稿" : "转录文本").font(.headline)
                    Text("\(text.count) 字").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    Spacer()
                    if !rows.isEmpty {
                        Picker("显示方式", selection: $segmented) {
                            Text("全文").tag(false)
                            Text("分段").tag(true)
                        }.labelsHidden().pickerStyle(.segmented).frame(width: 119)
                    }
                    Button { studio.copy(text) } label: { Label("拷贝", systemImage: "doc.on.doc") }
                }.padding(.horizontal, 18).padding(.vertical, 12)
                Divider()
                ScrollView {
                    if segmented {
                        LazyVStack(alignment: .leading, spacing: 19) {
                            ForEach(rows) { row in
                                HStack(alignment: .firstTextBaseline, spacing: 16) {
                                    Button(Format.time(row.start)) { player.seek(row.start, play: true) }
                                        .font(.system(size: 13, weight: .medium, design: .monospaced)).buttonStyle(.link)
                                        .disabled(player.unavailable)
                                    Text(row.text).font(.system(size: 16)).lineSpacing(6).textSelection(.enabled)
                                }
                            }
                        }.padding(20)
                    } else {
                        Text(text.isEmpty ? "未识别到可显示的文本" : text).font(.system(size: 16)).lineSpacing(7)
                            .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(20)
                    }
                }
            }
            HStack(spacing: 10) {
                Button { NSWorkspace.shared.activateFileViewerSelecting([item.output]) } label: {
                    ViewThatFits(in: .horizontal) {
                        Label("在访达中显示", systemImage: "folder")
                        Image(systemName: "folder")
                    }
                }.help("在访达中显示").accessibilityLabel("在访达中显示")
                Spacer()
                if item.kind == .transcribe {
                    Button("重新转录…") { studio.requestRetranscribe(item) }
                        .disabled(studio.job != nil || !item.hasSource)
                        .help(!item.hasSource ? "原音频文件不存在或已移动，无法重新转录。" :
                              studio.job != nil ? "请等待当前任务结束" : "选择模型和资源档位，生成新项目")
                }
                Button {
                    studio.sendToSpeech(item)
                } label: {
                    Label(item.kind == .speech ? "重新编辑" : "送到语音合成", systemImage: item.kind == .speech ? "square.and.pencil" : "speaker.wave.2")
                }.disabled(text.isEmpty)
                Button { studio.export(item) } label: {
                    Label(item.kind == .speech ? "导出 WAV…" : "导出文本…", systemImage: "square.and.arrow.up")
                }.buttonStyle(.borderedProminent).controlSize(.large)
            }
        }.task(id: item.id) {
            text = item.text().trimmingCharacters(in: .whitespacesAndNewlines)
            rows = item.segments()
            benchmark = item.benchmark()
        }
    }
}

struct RecentView: View {
    @Environment(Studio.self) private var studio
    var body: some View {
        if studio.projects.isEmpty {
            ContentUnavailableView("还没有项目", systemImage: "clock", description: Text("完成转录或合成后，结果会保存在这里。"))
        } else {
            List(studio.projects) { item in
                Button { studio.page = .project(item.id) } label: {
                    HStack(spacing: 15) {
                        Image(systemName: item.kind.symbol).foregroundStyle(.tint).font(.title3).frame(width: 28)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(item.title).font(.headline).lineLimit(1)
                            Text(item.model + "  ·  " + item.pace.title + "  ·  " + Format.time(item.duration)).font(.callout).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(item.date, format: .dateTime.month().day().hour().minute()).foregroundStyle(.secondary)
                        Image(systemName: "chevron.right").foregroundStyle(.tertiary)
                    }.padding(.vertical, 9).contentShape(Rectangle())
                }.buttonStyle(.plain).contextMenu { ProjectMenu(project: item) }
            }.listStyle(.inset)
        }
    }
}

struct ProjectMenu: View {
    @Environment(Studio.self) private var studio
    let project: Project
    var body: some View {
        Button("打开项目") { studio.page = .project(project.id) }
        if project.kind == .transcribe {
            Button("重新转录…") { studio.requestRetranscribe(project) }
                .disabled(studio.job != nil || !project.hasSource)
        }
        Button("在访达中显示") { NSWorkspace.shared.activateFileViewerSelecting([project.output]) }
        Button("导出…") { studio.export(project) }
        Divider()
        Button("移到废纸篓…", role: .destructive) { studio.removal = project }
    }
}
