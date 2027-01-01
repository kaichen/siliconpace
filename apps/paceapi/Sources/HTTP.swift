import Foundation
import NIOCore
import NIOHTTP1
import NIOPosix

// The pipeline permits one live request on each connection. Only the channel
// event loop accesses these fields. Worker completions return to that same loop.
private final class Connection: ChannelInboundHandler, @unchecked Sendable {
    typealias InboundIn = HTTPServerRequestPart
    private let service: Service
    private var connected = false
    private var closing = false
    private var request: HTTPRequestHead?
    private var response: Reply?
    private var job: InferenceJob?
    private var timer: Scheduled<Void>?
    private var deadline = NIODeadline.distantFuture
    private var writes = 0
    private var receivedEnd = false
    private var sentResponses = 0
    private let upload = DispatchQueue(label: "siliconpace.upload", qos: .userInitiated)

    init(_ service: Service) { self.service = service }

    func channelActive(context: ChannelHandlerContext) {
        guard service.connect() else { context.close(promise: nil); return }
        connected = true
        waitForHead(context.channel)
        context.fireChannelActive()
    }

    func channelInactive(context: ChannelHandlerContext) {
        if connected { service.disconnect() }
        closing = true
        timer?.cancel()
        job?.cancel.cancel()
        job = nil
        context.fireChannelInactive()
    }

    private func waitForHead(_ channel: Channel) {
        timer = channel.eventLoop.scheduleTask(in: .seconds(10)) { channel.close(promise: nil) }
    }

    private func expire(_ channel: Channel) {
        job?.cancel.cancel()
        if job?.started == true {
            channel.close(promise: nil)
        } else {
            finish(channel, .failure(APIError.timeout), close: true)
        }
    }

    func channelRead(context: ChannelHandlerContext, data: NIOAny) {
        guard connected && !closing else { return }
        let channel = context.channel
        do {
            switch unwrapInboundIn(data) {
            case .head(let head):
                timer?.cancel()
                request = head
                deadline = .now() + .milliseconds(Int64(service.timeoutMS))
                switch try service.route(head) {
                case .immediate(let reply):
                    response = reply
                case .inference(let endpoint):
                    job = try InferenceJob(service: service, endpoint: endpoint, channel: channel, head: head)
                }
                if head.headers.first(name: "expect")?.lowercased() == "100-continue" {
                    let response = HTTPResponseHead(version: head.version, status: .continue)
                    channel.writeAndFlush(HTTPServerResponsePart.head(response), promise: nil)
                }
                timer = channel.eventLoop.scheduleTask(in: .milliseconds(Int64(min(120_000, service.timeoutMS)))) { [weak self] in
                    self?.expire(channel)
                }
            case .body(let buffer):
                guard let job else { throw APIError(400, "Unexpected request body.") }
                if job.endpoint != .transcription { try job.body.append(Data(buffer.readableBytesView)) }
                else { receive(buffer, job: job) }
            case .end:
                if let response { finish(channel, response); return }
                guard let job else { throw APIError(400, "Incomplete request.") }
                timer?.cancel()
                timer = channel.eventLoop.scheduleTask(deadline: deadline) { [weak self] in
                    self?.expire(channel)
                }
                receivedEnd = true
                if writes == 0 { try start(job) }
            }
        } catch {
            finish(channel, .failure(error), close: true)
        }
    }

    // Multipart parsing writes to disk. Pause socket reads until the current
    // batch drains, so a stalled disk cannot block the other NIO connections.
    private func receive(_ buffer: ByteBuffer, job: InferenceJob) {
        let channel = job.channel
        if writes == 0 { channel.setOption(ChannelOptions.autoRead, value: false).whenFailure { _ in channel.close(promise: nil) } }
        writes += 1
        upload.async { [self] in
            let result = Result {
                try job.cancel.check()
                try job.body.append(Data(buffer.readableBytesView))
            }
            channel.eventLoop.execute { [self] in
                guard self.job === job, !closing else { return }
                writes -= 1
                do {
                    try result.get()
                    if writes == 0 {
                        channel.setOption(ChannelOptions.autoRead, value: true).whenFailure { _ in channel.close(promise: nil) }
                        if receivedEnd { try start(job) }
                    }
                } catch {
                    job.cancel.cancel()
                    finish(channel, .failure(error), close: true)
                }
            }
        }
    }

    private func start(_ job: InferenceJob) throws {
        let channel = job.channel
        // NIO pauses reads between the request end and the response end.
        // Arm one socket read for peer EOF while inference is running. If
        // it is a pipelined request instead, NIO keeps it in order.
        try channel.pipeline.syncOperations.context(handlerType: HTTPServerPipelineHandler.self).read()
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            let result = Result { try job.run() }
            channel.eventLoop.execute { [self] in
                guard self.job === job, !self.closing else { return }
                switch result {
                case .success(let reply):
                    self.finish(channel, reply, close: reply == nil && job.head.version == .http1_0)
                case .failure(let error):
                    if job.started { channel.close(promise: nil) }
                    else { self.finish(channel, .failure(error)) }
                }
            }
        }
    }

    private func finish(_ channel: Channel, _ reply: Reply?, close: Bool = false) {
        guard let head = request, !closing else { return }
        timer?.cancel()
        let keepAlive = head.isKeepAlive && !close
        if let reply {
            let h = Reply.head(head.version, status: reply.status, headers: reply.headers,
                               length: reply.body.count, keepAlive: keepAlive)
            channel.write(HTTPServerResponsePart.head(h), promise: nil)
            if !reply.body.isEmpty && head.method != .HEAD {
                var buffer = channel.allocator.buffer(capacity: reply.body.count)
                buffer.writeBytes(reply.body)
                channel.write(HTTPServerResponsePart.body(.byteBuffer(buffer)), promise: nil)
            }
        }
        // An outbound .end can immediately release a pipelined request.
        let pending = job
        job = nil
        request = nil
        response = nil
        closing = !keepAlive
        receivedEnd = false
        sentResponses += 1
        let sequence = sentResponses
        // A client can stop reading a large transcript, even on a connection
        // marked for close. Keep the write bounded and start idle time after it.
        let timeout = channel.eventLoop.scheduleTask(deadline: max(deadline, .now() + .seconds(1))) {
            channel.close(promise: nil)
        }
        let sent = channel.writeAndFlush(HTTPServerResponsePart.end(nil))
        sent.whenComplete { [weak self, pending] result in
            timeout.cancel()
            withExtendedLifetime(pending) {}
            guard keepAlive, case .success = result else { channel.close(promise: nil); return }
            guard let self, !self.closing, self.request == nil, self.sentResponses == sequence else { return }
            self.waitForHead(channel)
        }
    }

    func errorCaught(context: ChannelHandlerContext, error: Error) {
        context.close(promise: nil)
    }
}

func serve(_ options: Options, key: String) throws {
    let service = try Service(options: options, key: key)
    let pool = MultiThreadedEventLoopGroup(numberOfThreads: 2)
    defer { try? pool.syncShutdownGracefully() }

    let bootstrap = ServerBootstrap(group: pool)
        .serverChannelOption(ChannelOptions.backlog, value: 32)
        .serverChannelOption(ChannelOptions.socketOption(.so_reuseaddr), value: 1)
        .childChannelOption(ChannelOptions.socketOption(.tcp_nodelay), value: 1)
        .childChannelInitializer { channel in
            var limits = NIOHTTPDecoderLimitConfiguration()
            limits.maxHeaderFieldSize = 16384
            limits.maxHeaderListSize = 16384
            return channel.pipeline.configureHTTPServerPipeline(withDecoderLimitConfiguration: limits).flatMap {
                channel.pipeline.addHandler(Connection(service))
            }
        }
    let stop = Cancellation()
    let signals = onTermination { stop.cancel() }
    defer { signals.forEach { $0.cancel() } }
    try options.engines.start(stop)
    defer { options.engines.close() }
    let listener = try bootstrap.bind(host: options.host, port: options.port).wait()
    stop.onCancel { listener.close(promise: nil) }
    print("SiliconPace listening on http://\(options.host):\(options.port)")
    fflush(stdout)
    try listener.closeFuture.wait()
    service.drain()
}
