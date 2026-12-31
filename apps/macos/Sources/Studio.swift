import AppKit
import AVFoundation
import Observation
import SwiftUI
import UniformTypeIdentifiers

enum Page: Hashable {
    case transcribe, speech, models, service, recent, project(UUID)
    var tool: ToolKind? {
        switch self { case .transcribe: .transcribe; case .speech: .speech; default: nil }
    }
}

struct Media: Identifiable, Equatable {
    var id: URL { url }
    let url: URL
    var duration = 0.0
    var name: String { url.deletingPathExtension().lastPathComponent }
}

struct Segment: Decodable, Identifiable {
    let index: Int
    let text: String
    let start_sample: Double
    let end_sample: Double
    let sample_rate_hz: Double
    var id: Int { index }
    var start: Double { start_sample / max(sample_rate_hz, 1) }
    var end: Double { end_sample / max(sample_rate_hz, 1) }
}

struct Project: Identifiable, Codable, Hashable {
    let id: UUID
    let kind: ToolKind
    let title: String
    let date: Date
    let original: URL?
    let model: String
    let language: String
    let pace: Pace
    let duration: Double
    let elapsed: Double
    let voice: String?
    let aneJobs: Int?
    let modelID: String?
    let clean: Bool?

    var hasSource: Bool { original.map(Locations.exists) == true }
    func resolvedModelID() -> String? {
        modelID ?? ModelSpec.all.first { $0.kind == .transcribe && $0.name == model }?.id
    }
    func inferredClean() -> Bool {
        if let clean { return clean }
        guard let data = try? Data(contentsOf: result.appendingPathComponent("run.json")),
              let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return meta["transcript_mode"] as? String == "clean"
    }

    var folder: URL { Locations.jobs.appendingPathComponent(id.uuidString) }
    var result: URL { folder.appendingPathComponent("Result") }
    var output: URL { result.appendingPathComponent(kind == .speech ? "speech.wav" : "transcript.txt") }
    var audio: URL? { kind == .speech ? output : original }
    var textFile: URL { kind == .speech ? folder.appendingPathComponent("Input.txt") : output }
    func text() -> String { (try? String(contentsOf: textFile, encoding: .utf8)) ?? "" }
    func segments() -> [Segment] {
        guard kind == .transcribe,
              let s = try? String(contentsOf: result.appendingPathComponent("segments.jsonl"), encoding: .utf8) else { return [] }
        return s.split(separator: "\n").compactMap { try? JSONDecoder().decode(Segment.self, from: Data($0.utf8)) }
    }
    func save() throws {
        try JSONEncoder().encode(self).write(to: folder.appendingPathComponent("Project.json"), options: .atomic)
    }
    static func readAll() -> [Project] {
        let folders = (try? FileManager.default.contentsOfDirectory(at: Locations.jobs,
                                                     includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
        return folders.compactMap { folder -> Project? in
            guard let data = try? Data(contentsOf: folder.appendingPathComponent("Project.json")),
                  let item = try? JSONDecoder().decode(Project.self, from: data),
                  item.id.uuidString == folder.lastPathComponent, Locations.exists(item.output) else { return nil }
            return item
        }.sorted { $0.date > $1.date }
    }
}

struct JobProgress {
    let kind: ToolKind
    let title: String
    let modelID: String
    let index: Int
    let count: Int
    let started = Date()
    let sourceProjectID: UUID?
    var cancelling = false

    init(kind: ToolKind, title: String, modelID: String, index: Int, count: Int, sourceProjectID: UUID? = nil) {
        self.kind = kind
        self.title = title
        self.modelID = modelID
        self.index = index
        self.count = count
        self.sourceProjectID = sourceProjectID
    }
}

enum DropInput {
    static let audioExtensions: Set<String> = [
        "wav", "mp3", "mp4", "m4a", "mov", "avi", "mkv", "webm", "mpeg", "mpg", "ogg",
        "opus", "flac", "aiff", "aif", "aifc", "m4v", "caf", "aac", "wma", "m4b", "amr"
    ]
    static let textExtensions: Set<String> = ["txt", "md", "rtf", "text", "markdown"]
    static let types: [UTType] = [.fileURL, .plainText, .utf8PlainText, .rtf]
    static var mediaTypes: [UTType] {
        [.audio, .movie] + audioExtensions.compactMap { UTType(filenameExtension: $0) }
    }
    static var textTypes: [UTType] {
        [.plainText, .rtf] + textExtensions.compactMap { UTType(filenameExtension: $0) }
    }
    static func read(_ file: URL) throws -> String {
        guard Locations.size(file.resolvingSymlinksInPath()) <= 4 * 1024 * 1024 else {
            throw PaceError("文本文件超过 4 MB，请分成较短的文稿。")
        }
        let data = try Data(contentsOf: file)
        if file.pathExtension.lowercased() == "rtf",
           let rich = NSAttributedString(rtf: data, documentAttributes: nil) { return rich.string }
        if let text = String(data: data, encoding: .utf8) { return text.trimmingCharacters(in: CharacterSet(charactersIn: "\u{feff}")) }
        if data.starts(with: [0xff, 0xfe]) || data.starts(with: [0xfe, 0xff]),
           let text = String(data: data, encoding: .utf16) { return text }
        throw PaceError("无法读取 \(file.lastPathComponent)。请使用 UTF-8、UTF-16 或 RTF 文稿。")
    }
    static func value(from provider: NSItemProvider) async throws -> (URL?, String?) {
        guard let match = types.first(where: { provider.hasItemConformingToTypeIdentifier($0.identifier) }) else {
            throw PaceError("请拖入音频、视频或文字。")
        }
        let data: Data = try await withCheckedThrowingContinuation { continuation in
            provider.loadDataRepresentation(forTypeIdentifier: match.identifier) { data, error in
                if let data { continuation.resume(returning: data) }
                else { continuation.resume(throwing: error ?? PaceError("无法打开拖入的项目。")) }
            }
        }
        if match == .fileURL {
            guard let url = URL(dataRepresentation: data, relativeTo: nil), url.isFileURL else {
                throw PaceError("请从访达拖入本机文件。")
            }
            return (url, nil)
        }
        if match == .rtf { return (nil, NSAttributedString(rtf: data, documentAttributes: nil)?.string) }
        return (nil, String(data: data, encoding: .utf8))
    }
}

@MainActor @Observable final class Studio {
    let models = ModelLibrary()
    let service = LocalService()
    var page = Page.transcribe
    var projects = Project.readAll()
    var files = [Media]()
    var draft = "" {
        didSet { if draft != oldValue { recentSpeech = nil } }
    }
    var confirmClearDraft = false
    var asrLanguage = "auto"
    var spokenLanguage = "auto"
    var clean = false
    var voice = "auto"
    var instruction = ""
    var showingSetup = false
    var message: String?
    var alert: String?
    var removal: Project?
    var retranscribing: Project?
    var benchmarkProjectID: UUID?
    var job: JobProgress?
    var recentSpeech: Project?
    var handoff: Project?
    private var renderedVoice = ""
    private var renderedStyle = ""
    var speechSettingsChanged: Bool {
        guard let last = recentSpeech else { return false }
        return renderedVoice != voice || (voice == "instruct" && renderedStyle != instruction)
            || last.language != spokenLanguage || last.model != models.selected(.speech)?.name
    }
    var pace = Pace(rawValue: UserDefaults.standard.string(forKey: "pace") ?? "") ?? .balanced {
        didSet { UserDefaults.standard.set(pace.rawValue, forKey: "pace") }
    }
    var useANE = UserDefaults.standard.object(forKey: "ane") as? Bool ?? true {
        didSet { UserDefaults.standard.set(useANE, forKey: "ane") }
    }
    @ObservationIgnored private let engine = Child()
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var notification: Task<Void, Never>?

    var selected: Project? {
        guard case .project(let id) = page else { return nil }
        return projects.first { $0.id == id }
    }
    var title: String {
        switch page {
        case .transcribe: "音频转录"
        case .speech: "语音合成"
        case .service: "本地服务"
        case .models: "模型库"
        case .recent: "最近项目"
        case .project: selected?.title ?? "项目"
        }
    }
    var textReady: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
            (voice != "instruct" || !instruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }
    var ready: Bool {
        guard retranscribing == nil, !showingSetup, let kind = page.tool else { return false }
        return job == nil && models.selected(kind) != nil && (kind == .speech ? textReady : !files.isEmpty)
    }
    func inUse(_ item: ModelSpec) -> Bool {
        job?.modelID == item.id || service.active?.asrID == item.id || service.active?.ttsID == item.id
    }
    var missingModels: [ToolKind] {
        let requested = page.tool.map { [$0] } ?? (page == .service ? ToolKind.allCases : [])
        return requested.filter { models.selected($0) == nil }
    }
    func prepareModels() {
        if models.current != nil { page = .models }
        else if !missingModels.isEmpty { showingSetup = true }
    }
    func prepare() {
        if models.selected(.transcribe) == nil && models.selected(.speech) != nil { page = .speech }
    }
    func notice(_ text: String) {
        notification?.cancel()
        message = text
        notification = Task {
            try? await Task.sleep(for: .seconds(2.6))
            if !Task.isCancelled { message = nil }
        }
    }
    func copy(_ text: String, label: String = "已拷贝", secret: Bool = false) {
        let board = NSPasteboard.general
        board.clearContents()
        if secret {
            board.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType"))
        }
        board.setString(text, forType: .string)
        notice(label)
    }
    func newProject() {
        if page == .speech || selected?.kind == .speech {
            page = .speech
            if recentSpeech == nil && !draft.isEmpty { confirmClearDraft = true }
            else { draft = ""; recentSpeech = nil }
        } else {
            page = .transcribe
            if job?.kind != .transcribe { files = [] }
        }
    }
    func openFiles(text: Bool? = nil) {
        let panel = NSOpenPanel()
        let writing = text ?? (page == .speech)
        panel.allowedContentTypes = writing ? DropInput.textTypes : DropInput.mediaTypes
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.prompt = "导入"
        if panel.runModal() == .OK { receive(panel.urls) }
    }
    func drop(_ providers: [NSItemProvider]) -> Bool {
        guard !providers.isEmpty else { return false }
        Task {
            var urls = [URL]()
            var texts = [String]()
            do {
                for provider in providers {
                    let (file, text) = try await DropInput.value(from: provider)
                    if let file { urls.append(file) }
                    if let text { texts.append(text) }
                }
                receive(urls, text: texts.joined(separator: "\n\n"))
            } catch { alert = error.localizedDescription }
        }
        return true
    }
    func receive(_ urls: [URL], text: String = "") {
        var imported = [URL]()
        var fragments = text.isEmpty ? [] : [text]
        var failed = [String]()
        for url in urls {
            guard url.isFileURL else { continue }
            let ext = url.pathExtension.lowercased()
            if DropInput.textExtensions.contains(ext) {
                do { fragments.append(try DropInput.read(url)) }
                catch { failed.append(error.localizedDescription) }
            } else if DropInput.audioExtensions.contains(ext) || UTType(filenameExtension: ext)?.conforms(to: .audiovisualContent) == true {
                if !(files.contains { $0.url == url } || imported.contains(url)) { imported.append(url) }
            } else { failed.append("不支持 \(url.lastPathComponent)") }
        }
        for url in imported {
            files.append(Media(url: url))
            Task {
                guard let length = try? await AVURLAsset(url: url).load(.duration).seconds,
                      length.isFinite, length > 0, let i = files.firstIndex(where: { $0.url == url }) else { return }
                files[i].duration = length
            }
        }
        if !imported.isEmpty { page = .transcribe }
        else if !urls.isEmpty && urls.contains(where: { file in files.contains { $0.url == file } }) {
            page = .transcribe
            notice("文件已在待转录列表中")
        }
        if !fragments.isEmpty {
            let input = fragments.joined(separator: "\n\n")
            if !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                append(input)
                if !imported.isEmpty { notice("音视频已加入转录列表，文字已加入文稿") }
            } else { failed.append("文稿中没有可朗读的文字。") }
        }
        if !failed.isEmpty { alert = failed.prefix(3).joined(separator: "\n") }
    }
    func sendToSpeech(_ item: Project) {
        let text = item.text().trimmingCharacters(in: .whitespacesAndNewlines)
        let same = draft.trimmingCharacters(in: .whitespacesAndNewlines) == text
        if !same && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            handoff = item
            return
        }
        if !same { draft = text; recentSpeech = nil }
        page = .speech
    }
    func append(_ text: String) {
        if !draft.isEmpty && !draft.hasSuffix("\n") { draft += "\n\n" }
        draft += text
        recentSpeech = nil
        page = .speech
    }
    func stop() {
        job?.cancelling = true
        task?.cancel()
        engine.stop()
    }
    func shutdown() {
        models.cancel()
        stop()
        service.stop()
    }
    func start() {
        guard ready, let kind = page.tool, let model = models.selected(kind) else { return }
        let inputs: [Media?] = kind == .transcribe ? files.map { $0 } : [nil]
        run(inputs, model: model, pace: pace, language: kind == .speech ? spokenLanguage : asrLanguage, clean: clean)
    }
    func requestRetranscribe(_ item: Project) {
        guard job == nil, item.kind == .transcribe, item.hasSource else { return }
        retranscribing = item
    }
    func retranscribe(_ item: Project, model: ModelSpec, pace: Pace, language: String, clean: Bool) {
        guard job == nil, item.kind == .transcribe else { return }
        retranscribing = nil
        guard let url = item.original, Locations.exists(url) else {
            alert = "原音频文件不存在或已移动，无法重新转录。"
            return
        }
        guard model.kind == .transcribe, models.available.contains(model.id) else { return }
        run([Media(url: url)], model: model, pace: pace, language: language, clean: clean, source: item)
    }
    private func run(_ inputs: [Media?], model: ModelSpec, pace resource: Pace, language: String,
                     clean: Bool, source: Project? = nil) {
        let kind = model.kind
        let text = draft
        let selectedVoice = voice
        let style = instruction
        let mode = clean ? "clean" : "verbatim"
        let ane = useANE
        let initialPage = page
        let name = String(text.trimmingCharacters(in: .whitespacesAndNewlines).prefix(22)).components(separatedBy: .newlines)[0]
        func progress(_ i: Int) -> JobProgress {
            let title: String
            if let source { title = source.title }
            else if let media = inputs[i] {
                title = projects.first { $0.kind == .speech && $0.output == media.url }?.title ?? media.name
            } else { title = name }
            return JobProgress(kind: kind, title: title, modelID: model.id, index: i + 1,
                               count: inputs.count, sourceProjectID: source?.id)
        }
        let first = progress(0)
        job = first
        task = Task {
            var last: Project?
            var failures = [String]()
            defer { job = nil; task = nil }
            for (i, media) in inputs.enumerated() {
                guard !Task.isCancelled else { break }
                let current = i == 0 ? first : progress(i)
                job = current
                let title = current.title
                let id = UUID()
                let folder = Locations.jobs.appendingPathComponent(id.uuidString)
                let result = folder.appendingPathComponent("Result")
                let log = folder.appendingPathComponent("Process.log")
                let started = Date()
                do {
                    try Locations.mkdir(folder)
                    let code: Int32
                    if let media {
                        var args = ["transcribe", "--model", model.input.path, "--input", media.url.path,
                                    "--output-dir", result.path, "--language", language, "--transcript-mode", mode,
                                    "--profile", "throughput", "--segments", "--pace", resource.rawValue]
                        // A quick ⌘Return can precede AVFoundation's metadata callback.
                        var seconds = media.duration
                        if seconds <= 0 {
                            let probed = try? await AVURLAsset(url: media.url).load(.duration).seconds
                            if let probed, probed.isFinite && probed > 0 { seconds = probed }
                        }
                        let hybrid = ane && model.id != "nano" && (seconds > 35 || seconds <= 0)
                        if hybrid {
                            args += ["--ane-adaptive"]
                            if let cache = Accelerator.cache(for: model) { args += ["--ane-model-dir", cache.path] }
                        } else {
                            let slots = seconds > 0 ? Int(min(24, max(2, ceil(seconds / 30)))) : 24
                            args += ["--no-ane", "--enc-batch", seconds > 0 && seconds <= 35 ? "1" : String(min(8, slots)),
                                     "--dec-batch", String(slots)]
                        }
                        code = try await engine.run(Locations.engine.appendingPathComponent("build/pacetranscribe"), args, log: log)
                    } else {
                        let source = folder.appendingPathComponent("Input.txt")
                        try text.write(to: source, atomically: true, encoding: .utf8)
                        var args = ["synthesize", "--model", model.input.path,
                                    "--precision", model.id, "--input", source.path, "--language", language,
                                    "--pace", resource.rawValue, "--output-dir", result.path]
                        if selectedVoice == "instruct" { args += ["--instruct", style] }
                        else if selectedVoice != "auto" { args += ["--voice", selectedVoice] }
                        code = try await engine.run(Locations.engine.appendingPathComponent("build/pacespeech"), args, log: log)
                    }
                    try Task.checkCancellation()
                    guard code == 0 else {
                        let details = (try? String(contentsOf: log, encoding: .utf8))?.split(separator: "\n").last ?? ""
                        throw PaceError("处理失败。\(details.prefix(270))")
                    }
                    let data = try Data(contentsOf: result.appendingPathComponent("run.json"))
                    let meta = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                    let pcm = (meta?["pcm_samples"] as? NSNumber)?.doubleValue
                    let duration = meta?["audio_s"] as? Double ?? pcm.map { $0 / 16000 } ?? media?.duration ?? 0
                    let encoder = meta?["coreml_encoder"] as? [String: Any]
                    let finished = Project(id: id, kind: kind, title: title, date: started, original: media?.url,
                        model: model.name, language: language, pace: resource, duration: duration,
                        elapsed: Date().timeIntervalSince(started), voice: meta?["voice"] as? String,
                        aneJobs: encoder?["coreml_jobs"] as? Int, modelID: model.id,
                        clean: kind == .transcribe ? clean : nil)
                    guard Locations.exists(finished.output) else { throw PaceError("未能读取输出文件。") }
                    try finished.save()
                    projects.insert(finished, at: 0)
                    if let media, source == nil { files.removeAll { $0.url == media.url } }
                    if kind == .speech && draft == text {
                        renderedVoice = selectedVoice
                        renderedStyle = style
                        recentSpeech = finished
                    }
                    last = finished
                } catch {
                    try? FileManager.default.removeItem(at: folder)
                    if !Task.isCancelled { failures.append("\(title) · \(error.localizedDescription)") }
                }
            }
            if Task.isCancelled { notice(source == nil ? "已取消，保留已完成的项目" : "已取消重新转录") }
            else if !failures.isEmpty { alert = failures.prefix(2).joined(separator: "\n") }
            else if let last {
                if let source {
                    if page == .project(source.id) { page = .project(last.id) }
                    else { notice("重新转录完成 · 已存入最近项目") }
                } else if page == initialPage && kind == .transcribe && files.isEmpty { page = .project(last.id) }
                else if page != initialPage { notice("\(kind.title)完成 · 已存入最近项目") }
            }
        }
    }
    func remove(_ project: Project) {
        do {
            try FileManager.default.trashItem(at: project.folder, resultingItemURL: nil)
            if selected?.id == project.id { page = .recent }
            if recentSpeech?.id == project.id { recentSpeech = nil }
            if benchmarkProjectID == project.id { benchmarkProjectID = nil }
            if retranscribing?.id == project.id { retranscribing = nil }
            projects.removeAll { $0.id == project.id }
        } catch { alert = error.localizedDescription }
    }
    func saveOutput(_ item: Project, to url: URL) throws {
        if url.standardizedFileURL != item.output.standardizedFileURL {
            try Data(contentsOf: item.output, options: .mappedIfSafe).write(to: url, options: .atomic)
        }
    }
    func export(_ item: Project) {
        let save = NSSavePanel()
        save.allowedContentTypes = item.kind == .speech ? [.wav] : [.plainText]
        save.nameFieldStringValue = item.title.replacingOccurrences(of: "/", with: "-") + (item.kind == .speech ? ".wav" : ".txt")
        guard save.runModal() == .OK, let url = save.url else { return }
        do {
            try saveOutput(item, to: url)
            notice("已导出 \(url.lastPathComponent)")
        } catch { alert = error.localizedDescription }
    }
}
