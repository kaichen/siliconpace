import Foundation
import Darwin

func onTermination(_ action: @escaping () -> Void) -> [DispatchSourceSignal] {
    [SIGTERM, SIGINT].map { number in
        signal(number, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: number, queue: .global(qos: .userInitiated))
        source.setEventHandler(handler: action)
        source.resume()
        return source
    }
}

// OpenClaw's local fallback can run either worker without opening a listening
// socket or starting its peer. Only the result goes to stdout.
private func direct(_ mode: String, _ options: Options) throws {
    let cancel = Cancellation()
    let signals = onTermination { cancel.cancel() }
    defer { signals.forEach { $0.cancel() } }
    let engines = options.engines
    let directory = try temporaryDirectory()
    defer {
        engines.close()
        try? FileManager.default.removeItem(at: directory)
    }
    let input = FileHandle.standardInput
    let output = FileHandle.standardOutput
    if mode == "speech" {
        let bytes = try input.readToEnd() ?? Data()
        guard let text = String(data: bytes, encoding: .utf8), !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw APIError(400, "Invalid input.")
        }
        let wav = try engines.speech(["text": text, "language": "auto", "seed": 42], in: directory, cancel: cancel)
        let file = try engines.encode(wav.wav, format: options.format, speed: 1, in: directory, cancel: cancel)
        try output.write(contentsOf: Data(contentsOf: file, options: .mappedIfSafe))
    } else {
        let file = directory.appendingPathComponent("upload")
        guard FileManager.default.createFile(atPath: file.path, contents: nil, attributes: [.posixPermissions: 0o600]) else {
            throw APIError(500, "Cannot create local input.")
        }
        let writer = try FileHandle(forWritingTo: file)
        var size = 0
        while let data = try input.read(upToCount: 65536), !data.isEmpty {
            try cancel.check()
            size += data.count
            guard size <= 256 * 1024 * 1024 else { throw APIError(413, "Upload exceeds 256 MiB.") }
            try writer.write(contentsOf: data)
        }
        try writer.close()
        let source = try engines.decode(file, in: directory, cancel: cancel)
        let result = try engines.transcribe(source, language: options.language, in: directory, cancel: cancel)
        try output.write(contentsOf: Data((result.transcript["text"] as? String ?? "").utf8))
    }
}

signal(SIGPIPE, SIG_IGN)
do {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.contains("--help") || args.contains("-h") {
        print(Options.help)
    } else {
        let options = try Options(args)
        if let mode = options.direct, !options.check {
            try direct(mode, options)
        } else {
            let key = try options.validateServer()
            if !options.check { try serve(options, key: key) }
        }
    }
} catch {
    FileHandle.standardError.write(Data("PaceAPI: \(error)\n".utf8))
    exit(1)
}
