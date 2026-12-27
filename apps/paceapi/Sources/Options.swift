import Darwin
import Foundation
import Security

struct Options {
    static let help = """
    PaceAPI [--host IP] [--port PORT] [--key-file FILE] [--ane-model-dir DIR]
            [--asr-model FILE] [--speech-model DIR] [--speech-precision q8|q4]
            [--pace eco|balanced|max] [--batch-size auto|1|2|4] [--timeout-ms MS] [--check]
    Local fallback (stdin → stdout, no listener):
            --direct speech --format opus|mp3
            --direct transcriptions --language CODE
    """

    let root: URL
    let host: String
    let port: Int
    let key: URL
    let check: Bool
    let timeoutMS: Int
    let direct: String?
    let format: String
    let language: String
    let engines: Engines

    init(_ arguments: [String]) throws {
        let supported: Set<String> = ["host", "port", "key-file", "ane-model-dir", "asr-model", "speech-model",
                                      "speech-precision", "pace", "batch-size", "timeout-ms", "direct", "format", "language"]
        var options: [String: String] = [:]
        var args = arguments.makeIterator()
        var validate = false
        while let token = args.next() {
            if token == "--check" { validate = true; continue }
            let parts = token.dropFirst(2).split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard token.hasPrefix("--"), let option = parts.first.map(String.init), supported.contains(option),
                  let value = parts.count == 2 ? String(parts[1]) : args.next(), !value.isEmpty,
                  !value.hasPrefix("--") else { throw APIError(400, "Unknown or incomplete option. See --help.") }
            options[option] = value
        }
        host = options["host"] ?? "127.0.0.1"
        var ip = in_addr()
        guard inet_pton(AF_INET, host, &ip) == 1,
              host.hasPrefix("127.") || host.hasPrefix("10.") || host.hasPrefix("192.168.") ||
                (host.hasPrefix("172.") && (16...31).contains(Int(host.split(separator: ".")[1]) ?? 0)) else {
            throw APIError(400, "Use a specific loopback or private LAN address.")
        }
        guard let number = Int(options["port"] ?? "8765"), (1...65535).contains(number) else {
            throw APIError(400, "Invalid TCP port.")
        }
        port = number
        guard let ms = Int(options["timeout-ms"] ?? "300000"), (1...Int(Int32.max)).contains(ms) else {
            throw APIError(400, "Invalid --timeout-ms.")
        }
        timeoutMS = ms
        check = validate
        let precision = options["speech-precision"] ?? "q8"
        let pace = options["pace"] ?? "balanced"
        let batch = options["batch-size"] ?? "auto"
        guard ["eco", "balanced", "max"].contains(pace), ["auto", "1", "2", "4"].contains(batch) else {
            throw APIError(400, "Invalid --pace or --batch-size.")
        }
        guard ["q8", "q4"].contains(precision) else { throw APIError(400, "Invalid --speech-precision.") }
        direct = options["direct"]
        format = options["format"] ?? "mp3"
        language = options["language"] ?? "auto"
        guard direct == nil || direct == "transcriptions" || (direct == "speech" && ["opus", "mp3"].contains(format)) else {
            throw APIError(400, "Invalid direct mode or format.")
        }
        let fm = FileManager.default
        let executable = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
        root = executable.resolvingSymlinksInPath().deletingLastPathComponent().deletingLastPathComponent()
        func path(_ key: String) -> URL? { options[key].map { URL(fileURLWithPath: $0).standardizedFileURL } }
        key = path("key-file") ?? fm.homeDirectoryForCurrentUser.appendingPathComponent(".config/siliconpace/api.key")
        var tools = [root.appendingPathComponent("tools")]
        tools += (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":")
            .map { URL(fileURLWithPath: String($0)) }
        guard let ffmpeg = tools.map({ $0.appendingPathComponent("ffmpeg") }).first(where: { fm.isExecutableFile(atPath: $0.path) }) else {
            throw APIError(500, "FFmpeg is required.")
        }
        engines = Engines(root: root, asrModel: path("asr-model") ?? root.appendingPathComponent("models/cohere-transcribe-2-q8_0.gguf"),
                          speechModel: path("speech-model") ?? root.appendingPathComponent("models/ming-3.0-tts-0.5b"),
                          precision: precision, pace: pace, batchSize: batch, aneDir: path("ane-model-dir"), ffmpeg: ffmpeg)
    }

    func validateServer() throws -> String {
        let page = root.appendingPathComponent("apps/paceapi/index.html")
        guard FileManager.default.isReadableFile(atPath: page.path) else {
            throw APIError(500, "Missing \(page.path)")
        }
        try engines.check(preflight: check)
        let check = Process()
        let pipe = Pipe()
        check.executableURL = engines.ffmpeg
        check.arguments = ["-hide_banner", "-protocols"]
        check.standardOutput = pipe
        check.standardInput = FileHandle.nullDevice
        let finished = try launchChild(check)
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        finished.wait()
        guard check.terminationStatus == 0, String(decoding: data, as: UTF8.self).split(whereSeparator: \.isWhitespace).contains("fd") else {
            throw APIError(500, "FFmpeg needs the fd input protocol.")
        }
        return try apiKey(at: key)
    }
}

private func apiKey(at url: URL) throws -> String {
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true,
                                            attributes: [.posixPermissions: 0o700])
    var random = [UInt8](repeating: 0, count: 32)
    guard SecRandomCopyBytes(kSecRandomDefault, random.count, &random) == errSecSuccess else {
        throw APIError(500, "Cannot generate API key.")
    }
    let writer = open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
    if writer >= 0 {
        let file = FileHandle(fileDescriptor: writer, closeOnDealloc: true)
        let key = Data(random).base64EncodedString().replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
        try file.write(contentsOf: Data((key + "\n").utf8))
        try file.close()
    } else if errno != EEXIST { throw APIError(500, "Cannot create API key file.") }
    let invalid = APIError(500, "Invalid API key file.")
    let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
    guard fd >= 0 else { throw invalid }
    let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    var info = stat()
    guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size <= 4096 else { throw invalid }
    guard info.st_mode & 0o077 == 0 else { throw APIError(500, "API key file must be private (chmod 600).") }
    let token = String(decoding: try file.read(upToCount: 4096) ?? Data(), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    guard (32...256).contains(token.utf8.count), token.utf8.allSatisfy({ (33...126).contains($0) }) else { throw invalid }
    return token
}
