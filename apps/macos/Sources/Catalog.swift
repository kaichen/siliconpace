import AppKit
import CryptoKit
import Foundation
import Observation
import UniformTypeIdentifiers

enum ToolKind: String, Codable, CaseIterable, Identifiable {
    case transcribe, speech
    var id: String { rawValue }
    var title: String { self == .speech ? "语音合成" : "音频转录" }
    var symbol: String { self == .speech ? "speaker.wave.2" : "waveform" }
    var family: String { self == .speech ? "Ming 3.0 TTS" : "Cohere Transcribe 2" }
}

enum Pace: String, CaseIterable, Identifiable, Codable {
    case eco, balanced, max
    var id: String { rawValue }
    var title: String {
        switch self { case .eco: "节能"; case .balanced: "均衡"; case .max: "全速" }
    }
    var symbol: String {
        switch self { case .eco: "leaf"; case .balanced: "gauge.with.dots.needle.50percent"; case .max: "bolt.fill" }
    }
    var detail: String {
        switch self {
        case .eco: "减少 GPU 占用，优先让出资源"
        case .balanced: "根据前台负载动态调整"
        case .max: "优先完成任务，保留温控保护"
        }
    }
}

struct PaceError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct ModelFile: Codable {
    let name: String
    let size: Int64
    let hash: String
}

struct ModelSpec: Codable, Identifiable {
    let id: String
    let name: String
    let kind: ToolKind
    let repository: String
    let revision: String
    let prefix: String
    let files: [ModelFile]
    var bytes: Int64 { files.reduce(0) { $0 + $1.size } }
    var size: String { Format.size(bytes) }
    var folder: URL { Locations.models.appendingPathComponent(id) }
    var input: URL { kind == .speech ? folder : folder.appendingPathComponent(files[0].name) }
    var staging: URL { Locations.support.appendingPathComponent("Transfers/\(id)") }
    var rejected: URL { folder.appendingPathComponent(".invalid") }
    var partialSize: Int64 {
        files.reduce(0) { sum, file in
            let target = staging.appendingPathComponent(file.name)
            return sum + max(0, Locations.size(target), Locations.size(target.appendingPathExtension("download")))
        }
    }
    var experimental: Bool { id == "full3" || id == "full4" }
    var subtitle: String {
        switch id {
        case "full": "精度优先，适合会议与长录音"
        case "nano": "轻量快速，适合短语音"
        case "full3", "full4": "实验版本，长录音可能出现漏字"
        case "q4": "混合 4 位与 8 位，节省内存"
        default: "高精度合成，支持内置音色与朗读指令"
        }
    }
    var sourceURL: URL { URL(string: "https://huggingface.co/\(repository)/tree/\(revision)/\(prefix)")! }
    func complete(at directory: URL) -> Bool {
        files.allSatisfy { Locations.size(directory.appendingPathComponent($0.name)) == $0.size }
    }
    static let all: [ModelSpec] = {
        guard let data = try? Data(contentsOf: Locations.resources.appendingPathComponent("Models.json")),
              let result = try? JSONDecoder().decode([ModelSpec].self, from: data) else { return [] }
        return result
    }()
}

enum Locations {
    static let resources = Bundle.main.resourceURL!
    static let engine = resources.appendingPathComponent("Engine")
    static let support: URL = {
        #if MAC_TESTS
        if let root = ProcessInfo.processInfo.environment["PACE_TEST_ROOT"] {
            return URL(fileURLWithPath: root, isDirectory: true)
        }
        #endif
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("SiliconPace", isDirectory: true)
    }()
    static let models = support.appendingPathComponent("Models")
    static let jobs = support.appendingPathComponent("Projects")
    static let key = support.appendingPathComponent("api.key")
    static let home = FileManager.default.homeDirectoryForCurrentUser
    static let cache = home.appendingPathComponent(".cache/siliconpace")
    static let project: URL? = {
        let build = Bundle.main.bundleURL.deletingLastPathComponent()
        guard build.lastPathComponent == "build" else { return nil }
        let root = build.deletingLastPathComponent()
        guard exists(root.appendingPathComponent("apps/pacespeech/pyproject.toml")) else { return nil }
        return root
    }()
    static func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }
    static func mkdir(_ dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
    }
    static func size(_ url: URL) -> Int64 {
        guard let a = try? FileManager.default.attributesOfItem(atPath: url.path),
              a[.type] as? FileAttributeType == .typeRegular else { return -1 }
        return (a[.size] as? NSNumber)?.int64Value ?? -1
    }
}

enum Format {
    static func size(_ value: Int64) -> String {
        if value > 0 && value < 1_000_000 { return "\(max(1, Int(ceil(Double(value) / 1000)))) KB" }
        if value >= 1_000_000_000 { return String(format: "%.2f GB", Double(value) / 1e9) }
        return String(format: "%.0f MB", Double(value) / 1e6)
    }
    static func time(_ duration: Double) -> String {
        let s = duration.isFinite && duration > 0 ? Int(duration) : 0
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
                         : String(format: "%02d:%02d", s / 60, s % 60)
    }
}

// Only files from the pinned catalog enter the managed library. Source files
// stay in place, even when the user removes the imported copy.
enum Weights {
    static func candidates(_ item: ModelSpec, _ file: ModelFile) -> [URL] {
        #if MAC_TESTS
        if ProcessInfo.processInfo.environment["PACE_IGNORE_EXISTING"] == "1" { return [] }
        #endif
        var candidates = [URL]()
        if let models = Locations.project?.appendingPathComponent("models") {
            if item.kind == .transcribe {
                candidates.append(models.appendingPathComponent(file.name))
            } else {
                let ming = models.appendingPathComponent("ming-3.0-tts-0.5b")
                candidates.append(ming.appendingPathComponent(item.id + "/" + file.name))
                if !["config.json", "model.safetensors"].contains(file.name) {
                    candidates.append(ming.appendingPathComponent(file.name))
                }
            }
        }
        let hub = item.repository.replacingOccurrences(of: "/", with: "--")
        candidates.append(Locations.home.appendingPathComponent(".cache/huggingface/hub/models--\(hub)/blobs/\(file.hash)"))
        if item.kind == .speech && file.name == "model.safetensors" {
            let dir = Locations.cache.appendingPathComponent("pacespeech")
            let cached = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
            candidates += cached.filter { $0.lastPathComponent.hasPrefix("ming-\(item.id)-") && $0.pathExtension == "safetensors" }
        }
        return candidates.map { $0.resolvingSymlinksInPath() }.filter { Locations.size($0) == file.size }
    }

    static func check(_ file: ModelFile, at url: URL) async throws {
        guard Locations.size(url) == file.size else { throw PaceError("文件大小不匹配，请检查 \(file.name)。") }
        let stream = try FileHandle(forReadingFrom: url)
        defer { try? stream.close() }
        var sha = SHA256()
        while let chunk = try stream.read(upToCount: 2 * 1024 * 1024), !chunk.isEmpty {
            try Task.checkCancellation()
            sha.update(data: chunk)
        }
        guard sha.finalize().map({ String(format: "%02x", $0) }).joined() == file.hash else {
            throw PaceError("\(file.name) 校验未通过。请选择对应版本的原文件或重新下载。")
        }
    }

    static func localCopy(_ file: ModelFile, from source: URL, to target: URL) async throws {
        let src = source.resolvingSymlinksInPath()
        try await check(file, at: src)
        try Task.checkCancellation()
        try FileManager.default.copyItem(at: src, to: target)
    }
}

@MainActor @Observable
final class ModelLibrary {
    enum Action { case install, verify, load(URL) }
    var available: Set<String> = []
    var partial: [String: Int64] = [:]
    var damaged: Set<String> = []
    var current: String?
    var waiting: [String] = []
    var message = ""
    var completedBytes: Int64 = 0
    var verified: Set<String> = []
    var source = UserDefaults.standard.string(forKey: "downloadHost") ?? "hf-mirror.com" {
        didSet { UserDefaults.standard.set(source, forKey: "downloadHost") }
    }
    var recognition = UserDefaults.standard.string(forKey: "asrModel") ?? "full" {
        didSet { UserDefaults.standard.set(recognition, forKey: "asrModel") }
    }
    var speech = UserDefaults.standard.string(forKey: "ttsModel") ?? "q8" {
        didSet { UserDefaults.standard.set(speech, forKey: "ttsModel") }
    }
    var problem: String?
    var askRemove: ModelSpec?
    var runner = Child()
    @ObservationIgnored private var transfer: Task<Void, Never>?
    @ObservationIgnored private var watcher: Task<Void, Never>?

    init() { refresh() }
    func refresh() {
        available = Set(ModelSpec.all.filter { $0.complete(at: $0.folder) && !Locations.exists($0.rejected) }.map(\.id))
        damaged = Set(ModelSpec.all.filter { Locations.exists($0.folder) && !available.contains($0.id) }.map(\.id))
        partial = Dictionary(uniqueKeysWithValues: ModelSpec.all.map { ($0.id, $0.partialSize) })
        verified.formIntersection(available)
        for kind in ToolKind.allCases where selected(kind) == nil {
            if let first = installed(kind).first { choose(first) }
        }
    }
    func installed(_ kind: ToolKind) -> [ModelSpec] {
        ModelSpec.all.filter { $0.kind == kind && available.contains($0.id) }
    }
    func selected(_ kind: ToolKind) -> ModelSpec? {
        installed(kind).first { $0.id == (kind == .speech ? speech : recognition) }
    }
    func choose(_ spec: ModelSpec) {
        if spec.kind == .transcribe { recognition = spec.id } else { speech = spec.id }
    }
    func importModel(_ model: ModelSpec) {
        let panel = NSOpenPanel()
        panel.title = model.kind == .speech ? "选择包含 config.json 和权重的 \(model.id) 文件夹" : "选择 \(model.name) 的 GGUF 文件"
        panel.canChooseDirectories = model.kind == .speech
        panel.canChooseFiles = model.kind == .transcribe
        panel.prompt = "导入"
        if panel.runModal() == .OK, let url = panel.url { begin([model], .load(url)) }
    }
    func remove(_ model: ModelSpec) {
        do {
            let fm = FileManager.default
            if Locations.exists(model.staging) { try fm.trashItem(at: model.staging, resultingItemURL: nil) }
            if Locations.exists(model.folder) { try fm.trashItem(at: model.folder, resultingItemURL: nil) }
            refresh()
        } catch { problem = error.localizedDescription }
    }
    func cancel() {
        transfer?.cancel()
        runner.stop()
        waiting.removeAll()
    }
    func begin(_ items: [ModelSpec], _ action: Action = .install) {
        guard current == nil, let first = items.first else { return }
        current = first.id
        waiting = items.map(\.id)
        problem = nil
        transfer = Task {
            defer {
                watcher?.cancel()
                refresh()
                current = nil
                waiting = []
                message = ""
                transfer = nil
            }
            for item in items {
                if Task.isCancelled { break }
                current = item.id
                completedBytes = 0
                verified.remove(item.id)
                do {
                    try await perform(item, action)
                    refresh()
                    verified.insert(item.id)
                } catch {
                    if !Task.isCancelled {
                        if case .verify = action {
                            FileManager.default.createFile(atPath: item.rejected.path, contents: nil)
                        }
                        problem = "\(item.name) · \(error.localizedDescription)"
                    }
                    break
                }
            }
        }
    }
    private func perform(_ item: ModelSpec, _ action: Action) async throws {
        let fm = FileManager.default
        let staging = item.staging
        let verifying: Bool
        if case .verify = action { verifying = true } else { verifying = false }
        if !verifying {
            try Locations.mkdir(Locations.models)
            try Locations.mkdir(staging)
        }
        var finished: Int64 = 0
        for file in item.files {
            try Task.checkCancellation()
            let dest = staging.appendingPathComponent(file.name)
            if verifying {
                message = "校验 \(file.name)"
                try await Weights.check(file, at: item.folder.appendingPathComponent(file.name))
            } else if (try? await Weights.check(file, at: dest)) == nil {
                try Task.checkCancellation()
                if Locations.exists(dest) { try fm.removeItem(at: dest) }
                if case .load(let url) = action {
                    message = "导入 \(file.name)"
                    let src = item.kind == .speech ? url.appendingPathComponent(file.name) : url
                    try await Weights.localCopy(file, from: src, to: dest)
                } else {
                    message = "查找本机副本"
                    for candidate in Weights.candidates(item, file) {
                        try Task.checkCancellation()
                        message = "校验本机文件"
                        if (try? await Weights.localCopy(file, from: candidate, to: dest)) != nil { break }
                    }
                    if !Locations.exists(dest) {
                        try await download(file, model: item, target: dest, prior: finished)
                    }
                }
            }
            if !verifying {
                // A local import can finish a previously interrupted network transfer.
                let leftover = dest.appendingPathExtension("download")
                if Locations.exists(leftover) { try fm.removeItem(at: leftover) }
            }
            finished += file.size
            completedBytes = finished
        }
        try Task.checkCancellation()
        if verifying {
            if Locations.exists(item.rejected) { try fm.removeItem(at: item.rejected) }
            return
        }
        if Locations.exists(item.folder) {
            _ = try fm.replaceItemAt(item.folder, withItemAt: staging)
        } else {
            try fm.moveItem(at: staging, to: item.folder)
        }
    }
    private func download(_ file: ModelFile, model: ModelSpec, target: URL, prior: Int64,
                          resetAllowed: Bool = true) async throws {
        let tmp = target.appendingPathExtension("download")
        if Locations.size(tmp) >= file.size {
            if (try? await Weights.check(file, at: tmp)) != nil {
                try FileManager.default.moveItem(at: tmp, to: target)
                return
            }
            try Task.checkCancellation()
            try FileManager.default.removeItem(at: tmp)
        }
        let path = "\(model.repository)/resolve/\(model.revision)/\(model.prefix)\(file.name)"
        let hosts = source == "huggingface.co" ? [source] : ["hf-mirror.com", "huggingface.co"]
        for host in hosts {
            try Task.checkCancellation()
            let resumed = Locations.size(tmp) > 0
            message = (resumed ? "正在续传 · " : "正在下载 · ") + host
            watcher = Task {
                while !Task.isCancelled {
                    self.completedBytes = prior + max(0, min(file.size, Locations.size(tmp)))
                    try? await Task.sleep(for: .milliseconds(180))
                }
            }
            do {
                let result = try await runner.run(URL(fileURLWithPath: "/usr/bin/curl"), [
                    "--disable", "--proto", "=https", "--silent", "--show-error", "--fail", "--location",
                    "--connect-timeout", "15", "--speed-time", "45", "--speed-limit", "128",
                    "--retry", "2", "--continue-at", "-", "--output", tmp.path, "https://\(host)/\(path)"
                ], log: Locations.support.appendingPathComponent("Download.log"))
                watcher?.cancel()
                try Task.checkCancellation()
                if result == 33 && resumed && resetAllowed {
                    // The server rejected a range. A fresh transfer can still succeed.
                    try FileManager.default.removeItem(at: tmp)
                    try await download(file, model: model, target: target, prior: prior, resetAllowed: false)
                    return
                }
                guard result == 0 else { throw PaceError("下载失败。请检查网络或切换下载源后重试。") }
                message = "校验 \(file.name)"
                try await Weights.check(file, at: tmp)
                try FileManager.default.moveItem(at: tmp, to: target)
                return
            } catch {
                watcher?.cancel()
                try Task.checkCancellation()
                if Locations.size(tmp) >= file.size { try? FileManager.default.removeItem(at: tmp) }
                if host == hosts.last { throw error }
            }
        }
    }
}
