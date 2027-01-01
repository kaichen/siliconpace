import Foundation

struct SpeechRequest {
    let payload: [String: Any]
    let format: String
    let speed: Double
    let stream: Bool
}

struct TranscriptionRequest {
    let input: URL
    let language: String
    let format: String
}

private let maxJSON = 64 * 1024
private let maxUpload = 256 * 1024 * 1024
private let tooLarge = APIError(413, "Upload exceeds 256 MiB.")
private let jsonTooLarge = APIError(413, "JSON body too large.")
private let badBody = APIError(400, "Invalid multipart body.")
private let badFields = APIError(400, "Invalid multipart fields.")
private let incomplete = APIError(400, "Incomplete upload.")
private let whitespace = CharacterSet.whitespacesAndNewlines
    .subtracting(CharacterSet(charactersIn: "\u{0085}\u{200B}"))
    .union(CharacterSet(charactersIn: "\u{FEFF}"))

private func bounded(_ value: Any?, _ limit: Int, _ field: String) throws -> String {
    guard let text = value as? String, text.utf16.count <= limit else {
        throw APIError(400, "Invalid \(field).")
    }
    let trimmed = text.trimmingCharacters(in: whitespace)
    guard !trimmed.isEmpty else { throw APIError(400, "Invalid \(field).") }
    return trimmed
}

// JSONSerialization bridges both numbers and booleans to NSNumber.
private func number(_ value: Any) -> Double? {
    guard let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
    return n.doubleValue
}

// Foundation accepts trailing commas, UTF-16/32 and BOMs. The wire format is strict UTF-8 JSON.
private func validJSONFraming(_ data: Data) -> Bool {
    guard !data.starts(with: [0xef, 0xbb, 0xbf]) else { return false }
    var quoted = false, escaped = false, comma = false
    for byte in data {
        if byte == 0 { return false }
        if escaped { escaped = false; continue }
        if quoted && byte == 92 { escaped = true; continue }
        if byte == 34 { quoted.toggle() }
        if quoted || byte == 32 || (9...13).contains(byte) { continue }
        if comma && (byte == 93 || byte == 125) { return false }
        comma = byte == 44
    }
    return true
}

final class RequestBody {
    private var json = Data()
    private let form: Multipart?
    private var received = 0

    init(jsonBody: Bool, contentType: String, contentLength: Int?, directory: URL) throws {
        let type = contentType.lowercased()
        if jsonBody {
            guard type == "application/json" || type.hasPrefix("application/json;") else {
                throw APIError(415, "Expected application/json.")
            }
            guard (contentLength ?? 0) <= maxJSON else { throw jsonTooLarge }
            form = nil
        } else {
            guard (contentLength ?? 0) <= maxUpload + maxJSON else { throw tooLarge }
            guard type.hasPrefix("multipart/form-data;") else {
                throw APIError(415, "Expected multipart/form-data.")
            }
            guard let boundary = parameters(contentType)?["boundary"],
                  (1...70).contains(boundary.utf8.count), boundary.last != " ",
                  boundary.utf8.allSatisfy({ (32...126).contains($0) }) else {
                throw APIError(400, "Invalid multipart boundary.")
            }
            form = Multipart(boundary: boundary, input: directory.appendingPathComponent("upload"))
        }
    }

    func append(_ data: Data) throws {
        received += data.count
        if let form {
            guard received <= maxUpload + maxJSON else { throw tooLarge }
            try form.append(data)
        } else {
            guard received <= maxJSON else { throw jsonTooLarge }
            json.append(data)
        }
    }

    func finishJSON() throws -> [String: Any] {
        guard validJSONFraming(json),
              let object = try? JSONSerialization.jsonObject(with: json, options: .fragmentsAllowed) else {
            throw APIError(400, "Invalid JSON.")
        }
        guard let data = object as? [String: Any] else { throw APIError(400, "Expected a JSON object.") }
        return data
    }

    func finishSpeech() throws -> SpeechRequest {
        let data = try finishJSON()
        let allowed: Set<String> = ["model", "input", "voice", "instructions", "language",
                                    "speed", "seed", "response_format", "stream"]
        guard allowed.isSuperset(of: data.keys) else { throw APIError(400, "Unsupported speech parameter.") }
        guard let model = data["model"] as? String, ["pacespeech", "ming-3.0-tts-0.5b", "tts-1"].contains(model) else {
            throw APIError(400, "Use model pacespeech.")
        }
        guard let language = (data["language"] ?? "auto") as? String,
              ["auto", "zh", "en", "de", "es", "fr", "ko", "ja"].contains(language) else {
            throw APIError(400, "Unsupported language.")
        }
        guard let seed = number(data["seed"] ?? 42), UInt32(exactly: seed) != nil else {
            throw APIError(400, "Invalid seed.")
        }
        guard let speed = number(data["speed"] ?? 1), (0.25...4).contains(speed) else {
            throw APIError(400, "Speed must be 0.25 to 4.")
        }
        guard let format = (data["response_format"] ?? "mp3") as? String,
              ["wav", "mp3", "opus", "pcm", "flac", "aac"].contains(format) else {
            throw APIError(400, "Unsupported audio format.")
        }
        guard let flag = (data["stream"] ?? false) as? NSNumber, CFGetTypeID(flag) == CFBooleanGetTypeID() else {
            throw APIError(400, "stream must be a boolean.")
        }
        guard !flag.boolValue || ["pcm", "mp3", "opus"].contains(format) else {
            throw APIError(400, "Streaming requires pcm, mp3 or opus.")
        }
        var payload: [String: Any] = ["text": try bounded(data["input"], 4096, "input"),
                                      "language": language, "seed": Int(seed)]
        if let voice = data["voice"], !(voice is NSNull), !["auto", "alloy"].contains(voice as? String ?? "") {
            payload["voice"] = try bounded(voice, 80, "voice")
        }
        if let instructions = data["instructions"], !(instructions is NSNull) {
            guard payload["voice"] == nil else { throw APIError(400, "Choose a Ming voice or instructions.") }
            payload["instruct"] = try bounded(instructions, 512, "instructions")
        }
        return SpeechRequest(payload: payload, format: format, speed: speed, stream: flag.boolValue)
    }

    func finishTranscription() throws -> TranscriptionRequest {
        guard let form else { throw badBody }
        let fields = try form.finish()
        guard let model = fields["model"], ["pacetranscribe", "cohere-transcribe-2.0", "whisper-1"].contains(model) else {
            throw APIError(400, "Use model pacetranscribe.")
        }
        let language = fields["language"] ?? "auto"
        guard language == "auto" || ((2...3).contains(language.utf8.count) && language.utf8.allSatisfy({ (97...122).contains($0) })) else {
            throw APIError(400, "Invalid language.")
        }
        let format = fields["response_format"] ?? "json"
        guard ["text", "json", "verbose_json"].contains(format) else {
            throw APIError(400, "Unsupported transcription format.")
        }
        guard (fields["prompt"] ?? "").trimmingCharacters(in: whitespace).isEmpty else {
            throw APIError(400, "Cohere Transcribe does not accept a free-form prompt.")
        }
        let temperature = (fields["temperature"] ?? "").trimmingCharacters(in: whitespace)
        guard temperature.isEmpty || temperature.range(of: #"^0[xXbBoO]0+$"#, options: .regularExpression) != nil ||
                (temperature.range(of: #"^[0-9+eE.\-]+$"#, options: .regularExpression) != nil && Double(temperature) == 0) else {
            throw APIError(400, "Only greedy decoding is available.")
        }
        return TranscriptionRequest(input: form.input, language: language, format: format)
    }
}

// Parse MIME parameters without treating a semicolon inside a quoted filename as a separator.
private func parameters(_ header: String) -> [String: String]? {
    let scanner = Scanner(string: header)
    scanner.charactersToBeSkipped = nil
    let token = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'*+-.^_|~`")
    var result: [String: String] = [:]
    _ = scanner.scanUpToString(";")
    while !scanner.isAtEnd {
        guard scanner.scanString(";") != nil else { return nil }
        _ = scanner.scanCharacters(from: .whitespaces)
        guard let key = scanner.scanCharacters(from: token)?.lowercased(), result[key] == nil else { return nil }
        _ = scanner.scanCharacters(from: .whitespaces)
        guard scanner.scanString("=") != nil else { return nil }
        _ = scanner.scanCharacters(from: .whitespaces)
        if scanner.scanString("\"") != nil {
            var value = ""
            while scanner.scanString("\"") == nil {
                _ = scanner.scanString("\\")
                guard let character = scanner.scanCharacter() else { return nil }
                value.append(character)
            }
            result[key] = value
        } else {
            guard let value = scanner.scanCharacters(from: token) else { return nil }
            result[key] = value
        }
        _ = scanner.scanCharacters(from: .whitespaces)
    }
    return result
}

private final class Multipart {
    private enum Stage { case preamble, headers, field, file, done }
    private var stage = Stage.preamble
    private let marker: Data
    private let crlf = Data("\r\n".utf8)
    private let headerEnd = Data("\r\n\r\n".utf8)
    private let closing = Data("--".utf8)
    private var buffer = Data("\r\n".utf8) // The first boundary can start at byte zero.
    private var fields: [String: String] = [:]
    private var name = ""
    private var value = Data()
    private var file: FileHandle?
    private var fileSize = 0
    let input: URL

    init(boundary: String, input: URL) {
        marker = Data("\r\n--\(boundary)".utf8)
        self.input = input
    }

    func append(_ data: Data) throws {
        // Bound the working set independently of transport chunk sizes.
        var rest = data[...]
        while !rest.isEmpty && stage != .done {
            let chunk = rest.prefix(64 * 1024)
            buffer.append(chunk)
            rest = rest.dropFirst(chunk.count)
            try parse(final: false)
        }
    }

    func finish() throws -> [String: String] {
        try parse(final: true)
        guard stage == .done else { throw badBody }
        guard file != nil else { throw APIError(400, "A file field is required.") }
        return fields
    }

    private func parse(final: Bool) throws {
        while stage != .done {
            if stage == .headers {
                guard let end = buffer.range(of: headerEnd) else {
                    guard buffer.count < 16384 else { throw badBody }
                    return
                }
                guard end.upperBound - buffer.startIndex <= 16384 else { throw badBody }
                try startPart(String(decoding: buffer[..<end.lowerBound], as: UTF8.self))
                buffer.removeFirst(end.upperBound - buffer.startIndex)
                continue
            }

            // A prefix match inside audio isn't a delimiter. Wait for the suffix across
            // reads, and accept an unterminated closing line only at end of input.
            var search = buffer.startIndex
            var keep = marker.count - 1
            while let match = buffer.range(of: marker, in: search..<buffer.endIndex) {
                let tail = buffer[match.upperBound...]
                let last = tail.starts(with: closing)
                if tail.count < 2 || (last && tail.count < 4 && !final) {
                    keep = buffer.endIndex - match.lowerBound
                    break
                }
                if tail.starts(with: crlf) || (last && (tail.count == 2 || tail.dropFirst(2).starts(with: crlf))) {
                    try consume(buffer[..<match.lowerBound])
                    if stage == .file {
                        do { try file?.close() } catch { throw incomplete }
                    } else if stage == .field {
                        fields[name] = String(decoding: value, as: UTF8.self)
                        value.removeAll(keepingCapacity: true)
                    }
                    stage = last ? .done : .headers
                    buffer.removeFirst(match.upperBound + 2 - buffer.startIndex)
                    break
                }
                search = match.upperBound
            }
            if stage == .headers || stage == .done { continue }
            let count = max(0, buffer.count - keep)
            try consume(buffer.prefix(count))
            // Copy the short suffix. removeFirst alone retains the consumed upload storage.
            buffer = Data(buffer.dropFirst(count))
            return
        }
    }

    private func consume(_ bytes: Data) throws {
        guard !bytes.isEmpty else { return }
        if stage == .file {
            fileSize += bytes.count
            guard fileSize <= maxUpload else { throw tooLarge }
            do { try file?.write(contentsOf: bytes) } catch { throw incomplete }
        } else if stage == .field {
            guard value.count + bytes.count < 4096 else { throw badFields }
            value.append(bytes)
        }
    }

    private func startPart(_ header: String) throws {
        var headers: [String: String] = [:]
        for line in header.components(separatedBy: "\r\n") {
            guard let colon = line.firstIndex(of: ":"), colon != line.startIndex else { throw badBody }
            let key = line[..<colon].lowercased()
            guard headers[key] == nil else { throw badBody }
            headers[key] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        guard let disposition = headers["content-disposition"],
              disposition.lowercased().hasPrefix("form-data;"),
              let params = parameters(disposition), let key = params["name"] else { throw badFields }
        let type = headers["content-type"]?.components(separatedBy: ";").first?.lowercased()
        if type == "application/octet-stream" || !(params["filename"] ?? "").isEmpty || !(params["filename*"] ?? "").isEmpty {
            guard key == "file", file == nil else { throw badFields }
            let fd = open(input.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
            guard fd >= 0 else { throw incomplete }
            file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            stage = .file
        } else {
            // Five unique fields plus one file also bounds the number of parts.
            guard ["model", "language", "response_format", "prompt", "temperature"].contains(key),
                  fields[key] == nil else { throw badFields }
            name = key
            stage = .field
        }
    }
}
