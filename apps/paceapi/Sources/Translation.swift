import Foundation
import Metal

final class Translation {
    private let directory: URL
    private let executable: URL
    private let pace: String
    private let worker: JSONWorker
    private let lock = NSLock()
    private var backend: String?

    init(root: URL, directory: URL, pace: String) {
        self.directory = directory
        self.pace = pace
        let tool = root.appendingPathComponent("build/pacetranslate")
        executable = tool
        worker = JSONWorker {
            let p = Process()
            p.executableURL = tool
            p.arguments = ["worker", "--models-dir", directory.path, "--pace", pace]
            return p
        }
    }

    func close() { worker.close() }

    func status() -> [String: Any] {
        let fm = FileManager.default
        let files = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
        let packs = Set(files.compactMap { name -> String? in
            let base = name.hasSuffix(".gz") ? String(name.dropLast(3)) : name
            guard base.hasSuffix(".ttpack") else { return nil }
            return String(base.dropLast(7))
        })
        let languages = packs.filter { $0.range(of: "^[a-z]{2,3}$", options: .regularExpression) != nil }.sorted()
        let sources = languages.filter { packs.contains($0 + "_in") }
        let targets = languages.filter { packs.contains($0 + "_out") }
        let ready = fm.isExecutableFile(atPath: executable.path) && packs.contains("core") &&
                    !sources.isEmpty && !targets.isEmpty
        let current = lock.withLock { backend }
        return ["ready": ready, "models_dir": directory.path, "sources": sources, "targets": targets,
                "languages": languages, "backend": current ?? (MTLCreateSystemDefaultDevice() == nil ? "cpu" : "metal"),
                "pace": pace, "loaded": worker.loaded && current != nil]
    }

    func run(_ request: [String: Any], cancel: Cancellation) throws -> [String: Any] {
        let allowed: Set<String> = ["src", "tgt", "text", "texts", "is_html", "beam", "ctrl_mask", "pace"]
        guard allowed.isSuperset(of: request.keys) else { throw APIError(400, "Unsupported translation parameter.") }
        guard FileManager.default.isExecutableFile(atPath: executable.path) else {
            throw APIError(503, "PaceTranslate unavailable.")
        }
        var reply = try worker.request(request, cancel: cancel)
        guard reply["status"] as? String == "complete" else {
            throw APIError(reply["code"] as? Int == 400 ? 400 : 503,
                           reply["error"] as? String ?? "Translation failed.")
        }
        lock.withLock { backend = reply["backend"] as? String }
        reply.removeValue(forKey: "id")
        return reply
    }
}
