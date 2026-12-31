import SwiftUI
import AppKit
import UniformTypeIdentifiers

@MainActor final class ApplicationDelegate: NSObject, NSApplicationDelegate {
    weak var studio: Studio?
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
    func applicationWillTerminate(_ notification: Notification) { studio?.shutdown() }
}

@main
struct SiliconPaceApp: App {
    @NSApplicationDelegateAdaptor(ApplicationDelegate.self) private var delegate
    @State private var studio = Studio()
    var body: some Scene {
        WindowGroup("SiliconPace", id: "main") {
            RootView().environment(studio)
                .frame(minWidth: 865, minHeight: 585)
                .onAppear {
                    if delegate.studio == nil {
                        delegate.studio = studio
                        studio.prepare()
                        #if MAC_TESTS
                        MacChecks.launch(studio)
                        #endif
                    }
                }
                .onOpenURL { studio.receive([$0]) }
        }
        .defaultSize(width: 1080, height: 720)
        .windowResizability(.contentMinSize)
        .windowToolbarStyle(.unified)
        .commands {
            SidebarCommands()
            CommandGroup(replacing: .newItem) {
                Button(studio.page == .speech ? "新建文稿" : "新建项目") { studio.newProject() }
                    .keyboardShortcut("n").disabled(studio.job != nil)
                Button("导入音频或视频…") { studio.openFiles(text: false) }
                    .keyboardShortcut("o", modifiers: studio.page == .speech ? [.command, .shift] : [.command])
                Button("导入文稿…") { studio.openFiles(text: true) }
                    .keyboardShortcut("o", modifiers: studio.page == .speech ? [.command] : [.command, .shift])
                Divider()
                Button("导出结果…") {
                    if let chosen = studio.selected ?? (studio.page == .speech ? studio.recentSpeech : nil) { studio.export(chosen) }
                }.keyboardShortcut("s").disabled(studio.selected == nil && (studio.page != .speech || studio.recentSpeech == nil))
            }
            CommandMenu("语音") {
                Button("音频转录") { studio.page = .transcribe }.keyboardShortcut("1")
                Button("语音合成") { studio.page = .speech }.keyboardShortcut("2")
                Button("模型库") { studio.page = .models }.keyboardShortcut("3")
                Button("本地服务") { studio.page = .service }.keyboardShortcut("4")
                Button("最近项目") { studio.page = .recent }.keyboardShortcut("5")
                Divider()
                Button("开始处理") { studio.start() }.keyboardShortcut(.return, modifiers: .command).disabled(!studio.ready)
                Button("取消当前任务") { studio.stop() }.keyboardShortcut(".").disabled(studio.job == nil)
                Divider()
                Picker("资源档位", selection: $studio.pace) {
                    ForEach(Pace.allCases) { pace in Text(pace.title).tag(pace) }
                }
            }
        }
    }
}

struct RootView: View {
    @Environment(Studio.self) private var studio
    @State private var targeted = false
    @State private var columns: NavigationSplitViewVisibility = .all
    var body: some View {
        @Bindable var app = studio
        NavigationSplitView(columnVisibility: $columns) {
            Sidebar().navigationSplitViewColumnWidth(min: 180, ideal: 215, max: 282)
        } detail: {
            ZStack {
                Color(nsColor: .windowBackgroundColor).ignoresSafeArea()
                content
                if targeted {
                    ZStack {
                        RoundedRectangle(cornerRadius: 20).fill(.regularMaterial)
                        RoundedRectangle(cornerRadius: 20).strokeBorder(.tint, style: StrokeStyle(lineWidth: 2, dash: [7, 6]))
                        VStack(spacing: 14) {
                            Image(systemName: "arrow.down.doc.fill").font(.system(size: 43)).foregroundStyle(.tint)
                            Text("松开以导入").font(.title2.weight(.semibold))
                            Text("音视频加入转录列表，文字加入朗读文稿").foregroundStyle(.secondary)
                        }
                    }.padding(20).allowsHitTesting(false)
                }
            }
            .onDrop(of: DropInput.types, isTargeted: $targeted, perform: studio.drop)
            .navigationTitle(app.title)
            .toolbar { toolbar }
            .overlay(alignment: .bottom) {
                if let message = app.message {
                    Text(message).font(.callout.weight(.medium)).padding(.horizontal, 16).padding(.vertical, 9)
                        .background(.regularMaterial, in: Capsule()).shadow(color: .black.opacity(0.10), radius: 9, y: 2)
                        .padding(.bottom, 14).transition(.move(edge: .bottom).combined(with: .opacity))
                        .allowsHitTesting(false)
                }
            }
        }.navigationSplitViewStyle(.balanced)
            .sheet(isPresented: $app.showingSetup) { SetupSheet().environment(studio) }
            .sheet(item: $app.retranscribing) { item in
                RetranscribeSheet(item: item).environment(studio)
            }
            .alert("无法完成操作", isPresented: Binding(
                get: { app.alert != nil || app.models.problem != nil },
                set: { if !$0 { app.alert = nil; app.models.problem = nil } })
            ) { Button("好", role: .cancel) {} } message: { Text(app.alert ?? app.models.problem ?? "") }
            .alert("将模型移到废纸篓？", isPresented: Binding(
                get: { app.models.askRemove != nil },
                set: { if !$0 { app.models.askRemove = nil } }), presenting: app.models.askRemove) { item in
                Button("移到废纸篓", role: .destructive) {
                    if !app.inUse(item) { app.models.remove(item) }
                }
                Button("取消", role: .cancel) {}
            } message: { item in
                Text("将移除 \(item.name) 的应用内副本和未完成的下载。原文件和已生成的项目会保留。")
            }
            .alert("清空当前文稿？", isPresented: $app.confirmClearDraft) {
                Button("清空文稿", role: .destructive) { app.draft = "" }
                Button("取消", role: .cancel) {}
            } message: { Text("这份文稿尚未生成语音，清空后无法从最近项目找回。") }
            .alert("如何处理现有文稿？", isPresented: Binding(
                get: { app.handoff != nil }, set: { if !$0 { app.handoff = nil } }),
                presenting: app.handoff) { item in
                Button("追加到末尾") { app.append(item.text().trimmingCharacters(in: .whitespacesAndNewlines)) }
                Button("替换文稿", role: .destructive) {
                    app.draft = item.text().trimmingCharacters(in: .whitespacesAndNewlines)
                    app.recentSpeech = nil
                    app.page = .speech
                }
                Button("取消", role: .cancel) {}
            } message: { _ in Text("语音合成中已有内容。选择追加可以保留当前文字。") }
            .alert("将项目移到废纸篓？", isPresented: Binding(
                get: { app.removal != nil }, set: { if !$0 { app.removal = nil } }),
                presenting: app.removal) { item in
                Button("移到废纸篓", role: .destructive) { app.remove(item) }
                Button("取消", role: .cancel) {}
            } message: { item in Text("将移除“\(item.title)”的项目文件与结果。原始媒体及已导出的文件会保留。") }
    }

    @ViewBuilder private var content: some View {
        switch studio.page {
        case .transcribe:
            TranscribeWorkspace().padding(.horizontal, 34).padding(.vertical, 28).frame(maxWidth: 900)
        case .speech:
            SpeechWorkspace().padding(.horizontal, 34).padding(.vertical, 26).frame(maxWidth: 900)
        case .models: ModelsPage()
        case .service: ServicePage()
        case .recent: RecentView()
        case .project(let id):
            if let record = studio.selected {
                ProjectView(item: record).id(id).padding(.horizontal, 34).padding(.vertical, 26).frame(maxWidth: 900)
            } else { RecentView() }
        }
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .primaryAction) {
            Menu {
                ForEach(Pace.allCases) { value in
                    Button {
                        studio.pace = value
                        let note = studio.job == nil ? value.detail : "下个任务生效"
                        studio.notice(value.title + " · " + note + (studio.service.isActive ? "，服务重启后生效" : ""))
                    } label: {
                        Label(value.title, systemImage: studio.pace == value ? "checkmark" : value.symbol)
                        Text(value.detail)
                    }
                }
            } label: {
                Label(studio.pace.title, systemImage: studio.pace.symbol)
                    .labelStyle(.titleAndIcon)
            }.help("资源档位 · \(studio.pace.detail)").accessibilityLabel("资源档位，\(studio.pace.title)")
        }
        ToolbarItem(placement: .primaryAction) {
            Button { studio.newProject() } label: {
                Label("新建项目", systemImage: "square.and.pencil")
            }.help("新建项目 (⌘N)").disabled(studio.job != nil)
        }
    }
}

struct Sidebar: View {
    @Environment(Studio.self) private var app
    @Environment(\.colorScheme) private var scheme
    var body: some View {
        VStack(spacing: 0) {
            GeometryReader { frame in
                let limit = max(0, min(8, Int((frame.size.height - 300) / 33)))
                VStack(alignment: .leading, spacing: 3) {
                    group("工作台")
                    entry(.transcribe, "音频转录", "waveform", active: app.job?.kind == .transcribe && app.job?.sourceProjectID == nil)
                    entry(.speech, "语音合成", "speaker.wave.2", active: app.job?.kind == .speech)
                    group("管理").padding(.top, 18)
                    entry(.models, "模型库", "shippingbox", active: app.models.current != nil)
                    entry(.service, "本地服务", "server.rack")
                    group("资料库").padding(.top, 18)
                    entry(.recent, "最近项目", "clock")
                    let recent = app.projects.prefix(limit)
                    ForEach(recent) { item in
                        let duplicate = recent.contains { $0.id != item.id && $0.title == item.title && $0.kind == item.kind }
                        let summary = item.title + " · " + item.model + " · " + item.pace.title
                        entry(.project(item.id), duplicate ? summary : item.title,
                              item.kind == .transcribe ? "doc.text" : "waveform", compact: true)
                            .help(summary).contextMenu { ProjectMenu(project: item) }
                    }
                }.padding(.horizontal, 11).padding(.top, 10).padding(.bottom, 14)
            }
            if let job = app.job {
                Button {
                    if let id = job.sourceProjectID, app.projects.contains(where: { $0.id == id }) {
                        app.page = .project(id)
                    } else {
                        app.page = job.kind == .speech ? .speech : .transcribe
                    }
                } label: {
                    HStack(spacing: 9) {
                        ProgressView().controlSize(.small)
                        Text(job.title).font(.callout).lineLimit(1)
                        Spacer()
                    }.padding(12)
                }.buttonStyle(.plain).padding(6)
            } else {
                HStack(spacing: 8) {
                    Image(nsImage: NSApplication.shared.applicationIconImage).resizable().frame(width: 29, height: 29)
                    Text("SiliconPace").font(.system(size: 13, weight: .semibold))
                    Spacer()
                }.padding(.horizontal, 17).padding(.vertical, 14)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor).opacity(scheme == .dark ? 0.45 : 0.56))
        .onMoveCommand { direction in
            let pages: [Page] = [.transcribe, .speech, .models, .service, .recent] + app.projects.prefix(8).map { .project($0.id) }
            guard let index = pages.firstIndex(of: app.page) else { return }
            if direction == .up && index > 0 { app.page = pages[index - 1] }
            if direction == .down && index + 1 < pages.count { app.page = pages[index + 1] }
        }
    }
    private func group(_ name: String) -> some View {
        Text(name).font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
            .padding(.horizontal, 12).padding(.bottom, 3)
    }
    private func entry(_ page: Page, _ title: String, _ symbol: String, active: Bool = false, compact: Bool = false) -> some View {
        let chosen = app.page == page
        return Button { app.page = page } label: {
            HStack(spacing: 9) {
                Image(systemName: symbol)
                    .font(.system(size: compact ? 13 : 15, weight: .medium))
                    .foregroundStyle(compact && !chosen ? Color.secondary : Color.accentColor)
                    .frame(width: 20)
                Text(title).font(.system(size: compact ? 12.5 : 14, weight: chosen ? .medium : .regular))
                    .lineLimit(1).truncationMode(.tail)
                Spacer(minLength: 1)
                if active { ProgressView().controlSize(.mini) }
                if page == .service && app.service.isActive {
                    Circle().fill(app.service.ready ? Color.green : Color.orange).frame(width: 7, height: 7)
                }
            }.padding(.horizontal, 11).frame(height: compact ? 30 : 35).contentShape(Rectangle())
        }.buttonStyle(SidebarButton(chosen: chosen)).accessibilityAddTraits(chosen ? .isSelected : [])
    }
}

private struct SidebarButton: ButtonStyle {
    let chosen: Bool
    @State private var over = false
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background(chosen ? Color.accentColor.opacity(0.16) :
                            Color.primary.opacity(configuration.isPressed ? 0.12 : (over ? 0.055 : 0)),
                        in: RoundedRectangle(cornerRadius: 10))
            .onHover { over = $0 }
    }
}
