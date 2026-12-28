import Foundation

extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ value: T) {
        Swift.withUnsafeBytes(of: value.littleEndian) { append(contentsOf: $0) }
    }
}

// One 20 ms Opus packet per page. Delay the last page until we know the
// exact end granule, so packet padding never becomes part of the speech.
struct OggOpus {
    private static let table: [UInt32] = (0..<256).map { i in
        var value = UInt32(i) << 24
        for _ in 0..<8 { value = (value << 1) ^ (value >> 31 == 0 ? 0 : 0x04c11db7) }
        return value
    }
    private var sequence: UInt32 = 0
    private var position: UInt64 = 0
    private var previous: Data?
    private let delay: UInt16
    let frameLength: UInt64

    init(delay: UInt16, frameLength: UInt64) {
        self.delay = delay
        self.frameLength = frameLength
    }

    private mutating func page(_ packet: Data, flags: UInt8, granule: UInt64) throws -> Data {
        guard packet.count < 255 * 255 else { throw encodingFailure }
        var page = Data("OggS".utf8)
        page.append(0)
        page.append(flags)
        page.appendLE(granule)
        page.appendLE(UInt32(0x53504143))
        page.appendLE(sequence)
        sequence &+= 1
        page.appendLE(UInt32(0))
        page.append(UInt8(packet.count / 255 + 1))
        page.append(Data(repeating: 255, count: packet.count / 255))
        page.append(UInt8(packet.count % 255))
        page += packet
        var crc: UInt32 = 0
        for b in page { crc = crc << 8 ^ Self.table[Int(UInt8(truncatingIfNeeded: crc >> 24) ^ b)] }
        Swift.withUnsafeBytes(of: crc.littleEndian) { page.replaceSubrange(22..<26, with: $0) }
        return page
    }

    mutating func append(_ packet: Data, to out: inout Data) throws {
        if sequence == 0 {
            var head = Data("OpusHead".utf8)
            head.append(1)
            head.append(1)
            head.appendLE(delay)
            head.appendLE(UInt32(44100))
            head.appendLE(UInt16(0))
            head.append(0)
            let vendor = Data("SiliconPace".utf8)
            var tags = Data("OpusTags".utf8)
            tags.appendLE(UInt32(vendor.count))
            tags += vendor
            tags.appendLE(UInt32(0))
            out += try page(head, flags: 2, granule: 0)
            out += try page(tags, flags: 0, granule: 0)
        }
        if let previous {
            position += frameLength
            out += try page(previous, flags: 0, granule: position)
        }
        previous = packet
    }

    mutating func finish(frames: Int) throws -> Data {
        let end = UInt64((frames * 48000 + 22050) / 44100) + UInt64(delay)
        // The sample-rate converter can round a fractional last sample down
        // exactly on a packet boundary. Never invent another 20 ms of audio.
        guard let previous, end + 1 >= position, end <= position + frameLength + 1 else { throw encodingFailure }
        return try page(previous, flags: 4, granule: min(position + frameLength, max(position, end)))
    }
}
