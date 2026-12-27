import Foundation

struct APIError: Error, CustomStringConvertible {
    let status: Int
    let message: String
    init(_ status: Int, _ message: String) {
        self.status = status
        self.message = message
    }
    var description: String { message }
    static let timeout = APIError(504, "Audio job timed out.")
}

// Blocking child-process I/O is owned by a job, never by an HTTP event loop.
// Disconnects, encoder failures and deadlines must also unblock an in-flight read.
final class Cancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    private var handlers: [UUID: () -> Void] = [:]

    var cancelled: Bool { lock.withLock { stopped } }

    func check() throws {
        if cancelled { throw APIError.timeout }
    }

    @discardableResult func onCancel(_ handler: @escaping () -> Void) -> UUID {
        let id = UUID()
        let call = lock.withLock {
            if stopped { return true }
            handlers[id] = handler
            return false
        }
        if call { handler() }
        return id
    }

    func remove(_ token: UUID) {
        lock.withLock { handlers[token] = nil }
    }

    func cancel() {
        let pending = lock.withLock {
            stopped = true
            let callbacks = handlers.values
            handlers.removeAll()
            return callbacks
        }
        for callback in pending { callback() }
    }
}
