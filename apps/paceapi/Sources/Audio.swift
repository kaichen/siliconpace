import Foundation
import AVFoundation

private func duration(_ bytes: Int) throws -> Double {
    guard bytes > 0 else { throw APIError(400, "Audio is empty.") }
    guard bytes <= 7200 * 32000 else { throw APIError(413, "Audio exceeds two hours.") }
    return Double(bytes) / 32000
}

// Accept a canonical mono PCM16 header and one terminal data chunk.
// Capture and editing tools can insert padded LIST or JUNK chunks.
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
    func decode(_ input: URL, in directory: URL, cancel: Cancellation) throws -> (wav: URL, seconds: Double) {
        try cancel.check()
        let file = try FileHandle(forReadingFrom: input)
        defer { try? file.close() }
        if let count = try pcmBytes(file) { return (input, try duration(count)) }

        // Keep potentially malformed media out of the resident inference process.
        // The decoder accepts one local file and writes bounded PCM to stdout.
        let wav = directory.appendingPathComponent("input.wav")
        guard FileManager.default.createFile(atPath: wav.path, contents: Data(count: 44)) else {
            throw APIError(500, "Cannot create audio output.")
        }
        let output = try FileHandle(forWritingTo: wav)
        defer { try? output.close() }
        try output.seek(toOffset: 44)
        let process = Process()
        process.executableURL = decoder
        process.arguments = ["--decode-pcm", input.path]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        let finished = try launchChild(process)
        let token = cancel.onCancel { stopProcess(process) }
        defer { cancel.remove(token) }
        finished.wait()
        try cancel.check()
        if process.terminationStatus == 3 { throw APIError(413, "Audio exceeds two hours.") }
        guard process.terminationStatus == 0 else { throw APIError(400, "Cannot decode this audio file.") }
        let bytes = Int(try output.seekToEnd()) - 44
        let seconds = try duration(bytes)
        guard bytes.isMultiple(of: 2) else { throw APIError(400, "Incomplete audio sample.") }
        var header = Data("RIFF".utf8)
        header.appendLE(UInt32(36 + bytes))
        header += Data("WAVEfmt ".utf8)
        for n: UInt32 in [16, 0x00010001, 16000, 32000, 0x00100002] { header.appendLE(n) }
        header += Data("data".utf8)
        header.appendLE(UInt32(bytes))
        try output.seek(toOffset: 0)
        try output.write(contentsOf: header)
        return (wav, seconds)
    }

    func encode(_ wav: URL, format: String, speed: Double, in directory: URL, cancel: Cancellation) throws -> URL {
        try cancel.check()
        if format == "wav" && speed == 1 { return wav }
        let out = directory.appendingPathComponent("output." + format)
        let file = try AVAudioFile(forReading: wav)
        defer { file.close() }
        guard file.processingFormat == SpeechEncoder.source,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 16384) else {
            throw encodingFailure
        }
        let encoder = try SpeechEncoder(format: format, speed: speed, url: out, cancel: cancel,
                                        sourceFrames: Int(file.length))
        while file.framePosition < file.length {
            try cancel.check()
            try file.read(into: buffer)
            guard buffer.frameLength > 0 else { throw encodingFailure }
            try encoder.push(buffer)
        }
        try encoder.finish()
        return out
    }

    func stream(_ payload: [String: Any], format: String, speed: Double, in directory: URL,
                cancel: Cancellation, write: @escaping (Data) throws -> Void) throws {
        try cancel.check()
        let encoder = try SpeechEncoder(format: format, speed: speed, url: nil, cancel: cancel, write: write)
        _ = try synthesize(payload, in: directory, cancel: cancel) { try encoder.pushPCM($0) }
        try encoder.finish()
    }
}
