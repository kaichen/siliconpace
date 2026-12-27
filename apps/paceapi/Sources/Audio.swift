import Foundation

private let codecs = [
    "wav": ["-c:a", "pcm_s16le", "-f", "wav"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
    "opus": ["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"],
    "pcm": ["-ar", "24000", "-f", "s16le"],
    "flac": ["-f", "flac"],
    "aac": ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]
]

private func encoding(_ format: String, _ speed: Double) throws -> [String] {
    guard let codec = codecs[format] else { throw APIError(400, "Unsupported audio format.") }
    let stage = sqrt(speed)
    return (speed == 1 ? [] : ["-af", "atempo=\(stage),atempo=\(stage)"]) + codec
}

private func duration(_ bytes: Int) throws -> Double {
    guard bytes > 0 else { throw APIError(400, "Audio is empty.") }
    guard bytes <= 7200 * 32000 else { throw APIError(413, "Audio exceeds two hours.") }
    return Double(bytes) / 32000
}

// Accept a canonical mono PCM16 header and one terminal data chunk.
// FFmpeg exports can also contain padded LIST or JUNK chunks.
private func pcmBytes(_ file: FileHandle) throws -> Int? {
    let header = try file.read(upToCount: 4096) ?? Data()
    let size = try file.seekToEnd()
    func tag(_ pos: Int) -> String { String(decoding: header[pos..<(pos + 4)], as: UTF8.self) }
    func word(_ pos: Int) -> Int {
        header.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: pos, as: UInt32.self))) }
    }
    guard header.count >= 44, tag(0) == "RIFF", word(4) + 8 == size, tag(8) == "WAVE",
          tag(12) == "fmt ", word(16) == 16, word(20) == 0x00010001,
          word(24) == 16000, word(28) == 32000, word(32) == 0x00100002 else { return nil }
    var pos = 36
    while pos + 8 <= header.count {
        let length = word(pos + 4)
        switch tag(pos) {
        case "data" where length % 2 == 0 && pos + 8 + length == size: return length
        case "LIST", "JUNK": pos += 8 + length + length % 2
        default: return nil
        }
    }
    return nil
}

extension Engines {
    private func converter(_ arguments: [String]) -> Process {
        let process = Process()
        process.executableURL = ffmpeg
        process.arguments = ["-nostdin", "-v", "error"] + arguments
        process.standardError = FileHandle.nullDevice
        return process
    }

    private func run(_ args: [String], input: FileHandle = .nullDevice,
                     cancel: Cancellation, failure: APIError) throws {
        try cancel.check()
        let p = converter(args)
        p.standardInput = input
        p.standardOutput = FileHandle.nullDevice
        let finished = try launchChild(p)
        let token = cancel.onCancel { stopProcess(p) }
        defer { cancel.remove(token) }
        finished.wait()
        try cancel.check()
        guard p.terminationStatus == 0 else { throw failure }
    }

    func decode(_ input: URL, in directory: URL, cancel: Cancellation) throws -> (wav: URL, seconds: Double) {
        try cancel.check()
        let file = try FileHandle(forReadingFrom: input)
        defer { try? file.close() }
        if let count = try pcmBytes(file) { return (input, try duration(count)) }
        // Preserve seekability for MP4 while denying nested file and network URLs.
        try file.seek(toOffset: 0)
        let wav = directory.appendingPathComponent("input.wav")
        try run(["-xerror", "-protocol_whitelist", "fd", "-i", "fd:", "-map", "0:a:0", "-t", "7201",
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-bitexact", wav.path],
                input: file, cancel: cancel, failure: APIError(400, "Cannot decode this audio file."))
        let size = try wav.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        return (wav, try duration(size - 44))
    }

    func encode(_ wav: URL, format: String, speed: Double, in directory: URL, cancel: Cancellation) throws -> URL {
        try cancel.check()
        if format == "wav" && speed == 1 { return wav }
        let out = directory.appendingPathComponent("output." + format)
        try run(["-i", wav.path] + encoding(format, speed) + [out.path],
                cancel: cancel, failure: APIError(500, "Audio encoding failed."))
        return out
    }

    func stream(_ payload: [String: Any], format: String, speed: Double, in directory: URL,
                cancel: Cancellation, write: @escaping (Data) throws -> Void) throws {
        try cancel.check()
        let flags = format == "opus" ? ["-page_duration", "20000"] :
            format == "mp3" ? ["-write_xing", "0", "-id3v2_version", "0"] : []
        let args = ["-f", "s16le", "-ar", "44100", "-ac", "1", "-probesize", "32",
                    "-analyzeduration", "0", "-i", "pipe:0"]
        let p = try converter(args + encoding(format, speed) + flags + ["-flush_packets", "1", "pipe:1"])
        let input = Pipe(), output = Pipe()
        p.standardInput = input
        p.standardOutput = output
        let finished = try launchChild(p)
        let active = Cancellation()
        let token = cancel.onCancel { active.cancel() }
        let stop = active.onCancel { stopProcess(p) }
        defer { cancel.remove(token); active.remove(stop) }

        // One encoder owns the whole utterance. Drain concurrently so a full
        // output pipe never blocks its own input. Slow writes back up to TTS.
        let drain = DispatchGroup()
        DispatchQueue.global().async(group: drain) {
            var received = false
            do {
                while true {
                    let block = try readBlock(output.fileHandleForReading)
                    if block.isEmpty { break }
                    try active.check()
                    try write(block)
                    received = true
                }
            } catch { active.cancel() }
            finished.wait()
            if !received || p.terminationStatus != 0 { active.cancel() }
        }
        let sent = Result {
            try synthesize(payload, in: directory, cancel: active) { bytes in
                try input.fileHandleForWriting.write(contentsOf: bytes)
            }
        }
        let encoderFailed = active.cancelled
        if case .failure = sent { active.cancel() }
        try? input.fileHandleForWriting.close()
        drain.wait()
        try cancel.check()
        if !encoderFailed { _ = try sent.get() }
        guard !active.cancelled else { throw APIError(500, "Audio encoding failed.") }
    }
}
