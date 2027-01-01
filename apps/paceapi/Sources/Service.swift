import Darwin
import Foundation
import NIOCore
import NIOHTTP1

private let mimeTypes = ["wav": "audio/wav", "mp3": "audio/mpeg", "opus": "audio/ogg",
                         "pcm": "audio/pcm", "flac": "audio/flac", "aac": "audio/aac"]

private func ticks() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
private func ms(_ from: UInt64) -> Double { Double(ticks() - from) / 1_000_000 }
private func metric(_ label: String, _ value: Double) -> String { label + ";dur=" + String(format: "%.1f", value) }

struct Reply {
    var body: Data
    var status = 200
    var headers: [String: String] = [:]

    static func json(_ value: Any) throws -> Reply {
        Reply(body: try JSONSerialization.data(withJSONObject: value),
              headers: ["Content-Type": "application/json; charset=utf-8"])
    }

    static func failure(_ error: Error) -> Reply {
        let issue = error as? APIError ?? APIError(500, "Audio service unavailable.")
        let code = issue.status
        let type = code == 401 ? "authentication_error" : code == 429 ? "rate_limit_error" :
                   code >= 500 ? "server_error" : "invalid_request_error"
        let object: [String: Any] = ["error": ["type": type, "message": issue.message, "code": code]]
        var reply = (try? json(object)) ?? Reply(body: Data())
        reply.status = code
        if code == 401 { reply.headers["WWW-Authenticate"] = "Bearer" }
        if code == 429 { reply.headers["Retry-After"] = "2" }
        return reply
    }

    static func head(_ version: HTTPVersion, status: Int, headers: [String: String], length: Int?, keepAlive: Bool) -> HTTPResponseHead {
        var h = HTTPHeaders()
        h.add(name: "Cache-Control", value: "no-store")
        h.add(name: "X-Content-Type-Options", value: "nosniff")
        for (field, value) in headers { h.add(name: field, value: value) }
        if let length { h.add(name: "Content-Length", value: String(length)) }
        if !keepAlive { h.add(name: "Connection", value: "close") }
        else if version == .http1_0 { h.add(name: "Connection", value: "keep-alive") }
        return HTTPResponseHead(version: version, status: .init(statusCode: status), headers: h)
    }
}

enum Route {
    case immediate(Reply)
    case inference(Endpoint)
}

enum Endpoint {
    case speech, transcription, translation
}

final class Service: @unchecked Sendable {
    let engines: Engines
    let timeoutMS: Int
    private let loopback: Bool
    private let bearer: [UInt8]
    private let page: Reply
    private let models: Reply
    private let lock = NSLock()
    private var connections = 0
    private var pending = 0
    private var stopping = false
    private let jobs = DispatchGroup()
    private var busy = false
    private let lane = DispatchQueue(label: "siliconpace.inference", qos: .userInitiated)

    init(options: Options, key: String) throws {
        loopback = options.host.hasPrefix("127.")
        engines = options.engines
        timeoutMS = options.timeoutMS
        bearer = Array(("Bearer " + key).utf8)
        let policy = "default-src 'none'; connect-src 'self'; img-src data:; media-src blob:; " +
                     "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        page = Reply(body: try Data(contentsOf: options.root.appendingPathComponent("apps/paceapi/index.html")),
                     headers: ["Content-Type": "text/html; charset=utf-8", "Content-Security-Policy": policy])
        let list = ["pacespeech", "pacetranscribe"].map { id -> [String: Any] in
            ["id": id, "object": "model", "owned_by": "siliconpace", "created": 0]
        }
        models = try .json(["object": "list", "data": list])
    }

    func connect() -> Bool {
        lock.withLock {
            guard !stopping, connections < 32 else { return false }
            connections += 1
            return true
        }
    }
    func disconnect() { lock.withLock { connections -= 1 } }
    func reserve() throws {
        try lock.withLock {
            guard !stopping else { throw APIError(503, "Server is shutting down.") }
            guard pending < 4 else { throw APIError(429, "Inference queue is full.") }
            jobs.enter()
            pending += 1
        }
    }
    func release() {
        lock.withLock { pending -= 1 }
        jobs.leave()
    }

    func drain() {
        lock.withLock { stopping = true }
        _ = jobs.wait(timeout: .now() + 30)
    }

    func route(_ head: HTTPRequestHead) throws -> Route {
        let path = head.uri.prefix { $0 != "?" }
        if head.method == .GET {
            if path == "/" { return .immediate(page) }
            if path == "/health" {
                return .immediate(try .json(["status": "ok", "busy": lock.withLock { busy },
                                             "speech_loaded": engines.loaded, "transcription_loaded": engines.transcriptionLoaded]))
            }
        }
        let credentials = head.headers["authorization"]
        let header = Array((credentials.first ?? "").utf8)
        guard credentials.count == 1, header.count == bearer.count, timingsafe_bcmp(header, bearer, bearer.count) == 0 else {
            throw APIError(401, "Invalid or missing API key.")
        }
        if head.method == .GET && path == "/v1/models" { return .immediate(models) }
        if loopback && path == "/v1/translate/status" {
            guard head.method == .GET else { throw APIError(405, "GET required.") }
            return .immediate(try .json(engines.translation.status()))
        }
        if loopback && path == "/v1/translate" {
            guard head.method == .POST else { throw APIError(405, "POST required.") }
            return .inference(.translation)
        }
        let speech = path == "/v1/audio/speech"
        guard speech || path == "/v1/audio/transcriptions" else { throw APIError(404, "Unknown API endpoint.") }
        guard head.method == .POST else { throw APIError(405, "POST required.") }
        return .inference(speech ? .speech : .transcription)
    }

    // Only inference is serialized. Different jobs may upload, transcode and send
    // complete files concurrently. Live audio owns the lane until its encoder drains.
    func infer<T>(_ cancel: Cancellation, _ body: (UInt64, String) throws -> T) throws -> (T, String) {
        let queued = ticks()
        return try lane.sync {
            try cancel.check()
            let queue = metric("queue", ms(queued))
            let start = ticks()
            lock.withLock { busy = true }
            defer { lock.withLock { busy = false } }
            let value = try body(start, queue)
            return (value, queue + ", " + metric("infer", ms(start)))
        }
    }
}

func temporaryDirectory() throws -> URL {
    let fm = FileManager.default
    let url = fm.temporaryDirectory.appendingPathComponent("paceapi-" + UUID().uuidString, isDirectory: true)
    try fm.createDirectory(at: url, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    return url
}

// One request owns its upload, cancellation and inference admission. Releasing
// a connection cannot free a slot until the worker has actually stopped.
final class InferenceJob: @unchecked Sendable {
    let cancel = Cancellation()
    let body: RequestBody
    let channel: Channel
    let head: HTTPRequestHead
    private let service: Service
    let endpoint: Endpoint
    private let directory: URL
    private let receiving = ticks()
    private(set) var started = false  // channel event loop only

    init(service: Service, endpoint: Endpoint, channel: Channel, head: HTTPRequestHead) throws {
        try service.reserve()
        self.service = service
        self.channel = channel
        self.head = head
        self.endpoint = endpoint
        do {
            directory = try temporaryDirectory()
            do {
                body = try RequestBody(jsonBody: endpoint != .transcription, contentType: head.headers.first(name: "content-type") ?? "",
                                       contentLength: head.headers.first(name: "content-length").flatMap(Int.init),
                                       directory: directory)
            } catch {
                try? FileManager.default.removeItem(at: directory)
                throw error
            }
        } catch {
            service.release()
            throw error
        }
    }

    deinit {
        try? FileManager.default.removeItem(at: directory)
        service.release()
    }

    // Called on a worker queue. Waiting on the NIO write enforces backpressure
    // without blocking the socket event loop or buffering an entire utterance.
    private func begin(_ headers: [String: String], length: Int? = nil) throws {
        try channel.eventLoop.submit { [self] in
            try cancel.check()
            started = true
            let response = Reply.head(head.version, status: 200, headers: headers, length: length,
                                      keepAlive: head.isKeepAlive && (length != nil || head.version != .http1_0))
            channel.write(HTTPServerResponsePart.head(response), promise: nil)
        }.wait()
    }

    private func write(_ data: Data) throws {
        try cancel.check()
        var buffer = channel.allocator.buffer(capacity: data.count)
        buffer.writeBytes(data)
        try channel.writeAndFlush(HTTPServerResponsePart.body(.byteBuffer(buffer))).wait()
    }

    func run() throws -> Reply? {
        try cancel.check()
        let engines = service.engines
        if endpoint == .translation {
            let request = try body.finishJSON()
            let (value, timing) = try service.infer(cancel) { _, _ in
                try engines.translation.run(request, cancel: cancel)
            }
            var reply = try Reply.json(value)
            reply.headers["Server-Timing"] = timing
            return reply
        }
        if endpoint == .speech {
            let req = try body.finishSpeech()
            var headers = ["Content-Type": mimeTypes[req.format]!, "X-SiliconPace-Model": "pacespeech"]
            if req.stream {
                _ = try service.infer(cancel) { start, wait in
                    var first = true
                    try engines.stream(req.payload, format: req.format, speed: req.speed, in: directory, cancel: cancel) { [self] data in
                        if first {
                            headers["Server-Timing"] = wait + ", " + metric("first_audio", ms(start))
                            try begin(headers)
                            first = false
                        }
                        try write(data)
                    }
                }
                return nil
            }
            let (result, timing) = try service.infer(cancel) { _, _ in
                try engines.speech(req.payload, in: directory, cancel: cancel)
            }
            let audio = try engines.encode(result.wav, format: req.format, speed: req.speed, in: directory, cancel: cancel)
            let file = try FileHandle(forReadingFrom: audio)
            defer { try? file.close() }
            let size = try file.seekToEnd()
            try file.seek(toOffset: 0)
            headers["Server-Timing"] = timing
            headers[req.speed == 1 ? "X-Audio-Seconds" : "X-Source-Audio-Seconds"] = String(format: "%.3f", result.seconds)
            try begin(headers, length: Int(size))
            while let chunk = try file.read(upToCount: 65536), !chunk.isEmpty { try write(chunk) }
            return nil
        }

        let form = try body.finishTranscription()
        let upload = metric("upload", ms(receiving))
        let decoding = ticks()
        let source = try engines.decode(form.input, in: directory, cancel: cancel)
        let decoded = metric("decode_audio", ms(decoding))
        let (result, inference) = try service.infer(cancel) { _, _ in
            try engines.transcribe(source, language: form.language, in: directory, cancel: cancel)
        }
        let text = result.transcript["text"] as? String ?? ""
        let duration = result.transcript["duration"] as? Double ?? 0
        let details = ["startup", "ane_load", "ane", "wait"].map { metric($0, result.timing[$0] ?? 0) }
        var reply: Reply
        if form.format == "text" {
            reply = Reply(body: Data(text.utf8), headers: ["Content-Type": "text/plain; charset=utf-8"])
        } else if form.format == "json" {
            reply = try .json(["text": text])
        } else {
            reply = try .json(result.transcript)
        }
        reply.headers["Server-Timing"] = ([inference, upload, decoded] + details).joined(separator: ", ")
        reply.headers["X-SiliconPace-Model"] = "pacetranscribe"
        reply.headers["X-SiliconPace-ANE-Chunks"] = String(result.aneChunks)
        reply.headers["X-SiliconPace-ANE-Reused"] = result.aneReused ? "1" : "0"
        if result.decoderSlots > 0 { reply.headers["X-SiliconPace-Decoder-Slots"] = String(result.decoderSlots) }
        reply.headers["X-Audio-Seconds"] = String(format: "%.3f", duration)
        return reply
    }
}
