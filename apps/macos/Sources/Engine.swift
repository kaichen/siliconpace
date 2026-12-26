import AppKit
import Darwin
import Foundation
import Observation

/// One owner per process. Only terminate a task started by this app.
@MainActor final class Child {
    private(set) var process: Process?
    var running: Bool { process?.isRunning == true }

    func run(_ binary: URL, _ args: [String], log: URL) async throws -> Int32 {
        guard process == nil else { throw PaceError("上一个任务仍在退出，请稍后再试。") }
        try Task.checkCancellation()
        try Locations.mkdir(log.deletingLastPathComponent())
        FileManager.default.createFile(atPath: log.path, contents: nil, attributes: [.posixPermissions: 0o600])
        let writer = try FileHandle(forWritingTo: log)
        defer { try? writer.close() }
        try writer.truncate(atOffset: 0)
        let child = Process()
        child.executableURL = binary
        child.arguments = args
        child.currentDirectoryURL = Locations.engine
        var env = ProcessInfo.processInfo.environment
        for name in ["PYTHONPATH", "PYTHONHOME", "NODE_OPTIONS", "NODE_PATH", "VIRTUAL_ENV",
                     "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] { env.removeValue(forKey: name) }
        let paths = [Locations.engine.appendingPathComponent("tools").path, "/usr/bin", "/bin",
                     "/usr/sbin", "/sbin", "/opt/homebrew/bin", "/usr/local/bin",
                     Locations.home.appendingPathComponent(".local/bin").path,
                     Locations.home.appendingPathComponent(".local/share/mise/shims").path]
        env["PATH"] = paths.joined(separator: ":")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["SILICONPACE_PACE_LIB"] = Locations.engine.appendingPathComponent("build/libsiliconpace_pace.dylib").path
        child.environment = env
        child.standardInput = FileHandle.nullDevice
        child.standardOutput = writer
        child.standardError = writer
        process = child
        defer { process = nil }
        return try await withCheckedThrowingContinuation { continuation in
            child.terminationHandler = { task in continuation.resume(returning: task.terminationStatus) }
            do { try child.run() }
            catch {
                child.terminationHandler = nil
                continuation.resume(throwing: error)
            }
        }
    }

    func stop(grace: Double = 2) {
        guard let child = process, child.isRunning else { return }
        child.terminate()
        Task {
            try? await Task.sleep(for: .seconds(grace))
            if child.isRunning { kill(child.processIdentifier, SIGKILL) }
        }
    }
}

struct ServiceConfig: Equatable {
    let host: String
    let port: Int
    let pace: Pace
    let asrID: String
    let ttsID: String
    let ane: Bool
    var base: String { "http://\(host):\(port)" }
}

enum Accelerator {
    static func cache(for model: ModelSpec) -> URL? {
        guard model.kind == .transcribe, model.id != "nano" else { return nil }
        let digest = model.files[0].hash
        var options = [URL]()
        if let recipe = try? String(contentsOf: Locations.resources.appendingPathComponent("ANE.txt"), encoding: .utf8) {
            options.append(Locations.cache.appendingPathComponent("pacetranscribe/coreml/\(recipe)/\(digest)"))
        }
        if let project = Locations.project {
            let name = ["full": "full-ane-v2-s6-w8-ch", "full3": "full-ane-v2-q3_k_s-s6",
                        "full4": "full-ane-v2-q4_0-s6"][model.id]
            if let name { options.append(project.appendingPathComponent("build/coreml/\(name)")) }
        }
        return options.first { dir in
            guard Locations.exists(dir.appendingPathComponent("encoder-m3500.mlmodelc")),
                  let data = try? Data(contentsOf: dir.appendingPathComponent("encoder-m3500.json")),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
            return obj["source_gguf_sha256"] as? String == digest
        }
    }
}

enum ServiceState: String { case stopped = "已停止", starting = "启动中", ready = "运行中", stopping = "正在停止", failed = "未能启动" }

@MainActor @Observable final class LocalService {
    var host = "127.0.0.1"
    var port = UserDefaults.standard.string(forKey: "servicePort") ?? "8765"
    var addresses = LocalService.localAddresses()
    var state = ServiceState.stopped
    var active: ServiceConfig?
    var error: String?
    var busy = false
    var loaded = false
    var started: Date?
    var log: URL { Locations.support.appendingPathComponent("PaceAPI.log") }
    var isActive: Bool { active != nil }
    var ready: Bool { state == .ready }
    var validPort: Bool { Int(port).map { (1...65535).contains($0) } ?? false }

    @ObservationIgnored private let process = Child()
    @ObservationIgnored private var ping: Task<Void, Never>?
    private var relaunch: (() -> Void)?
    var restartPending: Bool { ready && relaunch != nil }
    @ObservationIgnored private var session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.connectionProxyDictionary = [:]
        configuration.timeoutIntervalForRequest = 2
        return URLSession(configuration: configuration)
    }()

    func config(_ library: ModelLibrary, _ pace: Pace, _ ane: Bool) -> ServiceConfig? {
        guard let asr = library.selected(.transcribe), let tts = library.selected(.speech),
              let port = Int(port), validPort, addresses.contains(host) else { return nil }
        return ServiceConfig(host: host, port: port, pace: pace, asrID: asr.id, ttsID: tts.id, ane: ane)
    }

    func start(_ library: ModelLibrary, _ pace: Pace, _ ane: Bool) {
        guard !isActive, let conf = config(library, pace, ane),
              let asr = library.selected(.transcribe), let speech = library.selected(.speech) else { return }
        if !Self.canListen(conf) {
            state = .failed
            error = "无法监听端口 \(conf.port)。请确认地址有效、端口未被占用。"
            return
        }
        error = nil
        active = conf
        state = .starting
        UserDefaults.standard.set(port, forKey: "servicePort")
        let engine = Locations.engine
        var args = [engine.appendingPathComponent("apps/paceapi/server.mjs").path,
                    "--host", conf.host, "--port", String(conf.port), "--pace", pace.rawValue,
                    "--key-file", Locations.key.path, "--asr-model", asr.input.path,
                    "--speech-model", speech.input.path, "--speech-precision", speech.id]
        if ane, let cache = Accelerator.cache(for: asr) { args += ["--ane-model-dir", cache.path] }
        Task {
            defer {
                ping?.cancel()
                active = nil
                loaded = false
                busy = false
                started = nil
                state = error == nil ? .stopped : .failed
                let next = relaunch
                relaunch = nil
                if state == .stopped { next?() }
            }
            guard state == .starting else { return }
            ping = Task { await self.monitor(conf) }
            do {
                _ = try await process.run(engine.appendingPathComponent("tools/node"), args, log: log)
                if state != .stopping && error == nil {
                    let text = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
                    if text.contains("EADDRINUSE") { error = "端口 \(conf.port) 已被其他服务占用。请更换端口。" }
                    else if text.contains("EADDRNOTAVAIL") { error = "此网络地址已不可用，请重新选择。" }
                    else if text.contains("API key") { error = "服务密钥格式或文件权限不正确。请检查 api.key。" }
                    else { error = "服务进程已退出。请检查已选模型或查看日志。" }
                }
            } catch { self.error = error.localizedDescription }
        }
    }

    private func monitor(_ conf: ServiceConfig) async {
        let launch = Date()
        var listening = false
        var misses = 0
        while !Task.isCancelled && active == conf && state != .stopping {
            try? await Task.sleep(for: .milliseconds(ready ? 2400 : 330))
            if Task.isCancelled || state == .stopping { return }
            if !listening {
                let text = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
                listening = text.contains("SiliconPace listening on \(conf.base)")
            }
            if listening, let url = URL(string: conf.base + "/health"),
               let (data, response) = try? await session.data(from: url),
               (response as? HTTPURLResponse)?.statusCode == 200,
               let status = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               status["status"] as? String == "ok" {
                guard !Task.isCancelled, active == conf, state != .stopping else { return }
                started = started ?? Date()
                state = .ready
                busy = status["busy"] as? Bool == true
                loaded = status["speech_loaded"] as? Bool == true && status["transcription_loaded"] as? Bool == true
                misses = 0
                if restartPending && !busy {
                    beginStopping()
                    return
                }
            } else {
                misses += 1
                if (ready && misses >= 4) || (!ready && Date().timeIntervalSince(launch) > 150) {
                    error = "服务长时间未响应，已停止本次运行。"
                    stop()
                    return
                }
            }
        }
    }

    func restart(_ library: ModelLibrary, _ pace: Pace, _ ane: Bool) {
        guard ready else { return }
        relaunch = { [weak self] in self?.start(library, pace, ane) }
        if !busy { beginStopping() }
    }
    func cancelRestart() { relaunch = nil }
    func stop() {
        cancelRestart()
        beginStopping()
    }
    private func beginStopping() {
        guard active != nil else { return }
        state = .stopping
        ping?.cancel()
        process.stop(grace: 8)
    }

    // Check the chosen local binding before allocating two resident workers.
    // The Node listener still owns the final bind and handles a competing start.
    private static func canListen(_ config: ServiceConfig) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var enabled: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = UInt16(config.port).bigEndian
        guard inet_pton(AF_INET, config.host, &address.sin_addr) == 1 else { return false }
        return withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
            }
        }
    }

    static func localAddresses() -> [String] {
        var list: UnsafeMutablePointer<ifaddrs>?
        var result = ["127.0.0.1"]
        guard getifaddrs(&list) == 0, let first = list else { return result }
        defer { freeifaddrs(first) }
        for item in sequence(first: first, next: { $0.pointee.ifa_next }) {
            guard let addr = item.pointee.ifa_addr, addr.pointee.sa_family == AF_INET,
                  (item.pointee.ifa_flags & UInt32(IFF_UP)) != 0 else { continue }
            var name = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &name, socklen_t(name.count), nil, 0, NI_NUMERICHOST) == 0 {
                let ip = String(cString: name)
                let parts = ip.split(separator: ".").compactMap { Int($0) }
                if parts.count == 4, !result.contains(ip),
                   parts[0] == 10 || (parts[0] == 192 && parts[1] == 168) ||
                       (parts[0] == 172 && (16...31).contains(parts[1])) { result.append(ip) }
            }
        }
        return result
    }
}
