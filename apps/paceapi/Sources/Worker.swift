import Foundation
import Darwin

// Register before launch. FFmpeg can exit before its stdout reaches EOF on
// the drain queue. Cross-thread waitUntilExit can then park in a CFRunLoop.
func launchChild(_ process: Process) throws -> DispatchSemaphore {
    let finished = DispatchSemaphore(value: 0)
    process.terminationHandler = { _ in finished.signal() }
    try process.run()
    return finished
}

func stopProcess(_ process: Process) {
    if process.isRunning { kill(process.processIdentifier, SIGKILL) }
}

// Read whatever is ready. Waiting to fill a block would stall both JSONL
// replies and first audio when the producer pauses between sentences.
func readBlock(_ handle: FileHandle) throws -> Data {
    var block = Data(count: 65536)
    while true {
        let n = block.withUnsafeMutableBytes { Darwin.read(handle.fileDescriptor, $0.baseAddress, $0.count) }
        if n >= 0 { block.count = n; return block }
        if errno != EINTR { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }
}

// The inference lane owns protocol I/O. Health and shutdown may run concurrently.
final class JSONWorker {
    private let launch: () -> Process
    private let lock = NSLock()
    private var child: (process: Process, finished: DispatchSemaphore)?
    private var ready = false
    private var sequence = 0
    private var buffer = Data()
    private let failure = APIError(500, "Audio service unavailable.")

    init(_ launch: @escaping () -> Process) { self.launch = launch }

    var loaded: Bool { lock.withLock { ready && child?.process.isRunning == true } }

    func close() {
        let old = lock.withLock {
            defer { child = nil; ready = false }
            return child
        }
        if let old {
            stopProcess(old.process)
            old.finished.wait()
        }
    }

    private func read(_ process: Process, _ cancel: Cancellation) throws -> [String: Any] {
        guard let pipe = process.standardOutput as? Pipe else { throw failure }
        while true {
            try cancel.check()
            if let end = buffer.firstIndex(of: 10) {
                let row = buffer[..<end]
                buffer.removeSubrange(...end)
                guard let reply = try JSONSerialization.jsonObject(with: row) as? [String: Any] else { throw failure }
                return reply
            }
            let block = try readBlock(pipe.fileHandleForReading)
            guard !block.isEmpty else { throw failure }
            buffer.append(block)
        }
    }

    func start(_ cancel: Cancellation) throws {
        try cancel.check()
        if loaded { return }
        close()
        buffer = Data()
        let process = launch()
        process.standardInput = Pipe()
        process.standardOutput = Pipe()
        try lock.withLock {
            child = (process, try launchChild(process))
        }
        let token = cancel.onCancel { stopProcess(process) }
        let deadline = DispatchTime.now() + 120
        let timeout = DispatchWorkItem { [weak process] in if let process { stopProcess(process) } }
        DispatchQueue.global().asyncAfter(deadline: deadline, execute: timeout)
        defer { timeout.cancel(); cancel.remove(token) }
        do {
            guard try read(process, cancel)["status"] as? String == "ready" else { throw failure }
            try cancel.check()
            lock.withLock { ready = child?.process === process }
        } catch {
            close()
            try cancel.check()
            if DispatchTime.now() >= deadline { throw APIError.timeout }
            throw error
        }
    }

    func request(_ payload: [String: Any], cancel: Cancellation,
                 audio: ((Data) throws -> Void)? = nil) throws -> [String: Any] {
        try start(cancel)
        guard let process = lock.withLock({ child?.process }), let pipe = process.standardInput as? Pipe else { throw failure }
        let token = cancel.onCancel { stopProcess(process) }
        defer { cancel.remove(token) }
        do {
            sequence += 1
            var message = payload
            message["id"] = sequence
            var line = try JSONSerialization.data(withJSONObject: message)
            line.append(10)
            try pipe.fileHandleForWriting.write(contentsOf: line)
            while true {
                let reply = try read(process, cancel)
                guard let id = reply["id"] as? NSNumber, CFGetTypeID(id) != CFBooleanGetTypeID(),
                      id == NSNumber(value: sequence) else { throw failure }
                switch reply["status"] as? String {
                case "complete", "error": return reply
                case "audio":
                    guard let audio, reply["sample_rate"] as? Int == 44100,
                          let pcm = reply["pcm"] as? String, let chunk = Data(base64Encoded: pcm) else { throw failure }
                    try audio(chunk)
                default: throw failure
                }
            }
        } catch {
            close()
            try cancel.check()
            throw error
        }
    }
}
