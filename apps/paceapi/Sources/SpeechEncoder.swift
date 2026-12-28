import AVFoundation
import CMP3
import Foundation

let encodingFailure = APIError(500, "Audio encoding failed.")

// One stateful encoder per response, shared by the file and live paths. Writes
// are synchronous so slow HTTP clients apply backpressure all the way to Ming.
final class SpeechEncoder {
    static let source = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1)!
    private let cancel: Cancellation
    private let rate: SpeechRate?
    private var file: AVAudioFile?
    private var flac: FLACWriter?
    private var handle: FileHandle?
    private var mp3: OpaquePointer?
    private var converter: AVAudioConverter?
    private var ogg: OggOpus?
    private var frames = 0
    private let write: (Data) throws -> Void

    init(format: String, speed: Double, url: URL?, cancel: Cancellation, sourceFrames: Int = 0,
         write: ((Data) throws -> Void)? = nil) throws {
        self.cancel = cancel
        rate = speed == 1 ? nil : try SpeechRate(speed: speed)
        if let url, format == "flac" {
            flac = try FLACWriter(url: url, frames: Int((Double(sourceFrames) / speed).rounded()))
            self.write = { _ in throw encodingFailure }
            return
        }
        if let url, ["wav", "aac"].contains(format) {
            var settings: [String: Any] = [AVSampleRateKey: 44100, AVNumberOfChannelsKey: 1]
            switch format {
            case "aac":
                settings[AVFormatIDKey] = kAudioFormatMPEG4AAC
                settings[AVEncoderBitRateKey] = 128000
            default:
                settings[AVFormatIDKey] = kAudioFormatLinearPCM
                settings[AVLinearPCMBitDepthKey] = 16
            }
            file = try AVAudioFile(forWriting: url, settings: settings)
            self.write = { _ in throw encodingFailure }
            return
        }
        if let url {
            guard FileManager.default.createFile(atPath: url.path, contents: nil) else { throw encodingFailure }
            let sink = try FileHandle(forWritingTo: url)
            handle = sink
            self.write = { try sink.write(contentsOf: $0) }
        } else if let write { self.write = write }
        else { throw encodingFailure }

        switch format {
        case "mp3":
            mp3 = sp_mp3_open(url == nil ? 1 : 0)
            if mp3 == nil { throw encodingFailure }
        case "opus":
            var desc = AudioStreamBasicDescription(mSampleRate: 48000, mFormatID: kAudioFormatOpus,
                mFormatFlags: 0, mBytesPerPacket: 0, mFramesPerPacket: 960, mBytesPerFrame: 0,
                mChannelsPerFrame: 1, mBitsPerChannel: 0, mReserved: 0)
            guard let dst = AVAudioFormat(streamDescription: &desc),
                  let c = AVAudioConverter(from: Self.source, to: dst) else { throw encodingFailure }
            c.bitRate = 64000
            converter = c
            ogg = OggOpus(delay: UInt16(c.primeInfo.leadingFrames), frameLength: UInt64(desc.mFramesPerPacket))
        case "pcm":
            guard let dst = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 24000, channels: 1, interleaved: true),
                  let c = AVAudioConverter(from: Self.source, to: dst) else { throw encodingFailure }
            converter = c
        default: throw APIError(400, "Unsupported audio format.")
        }
    }

    deinit {
        if let mp3 { sp_mp3_close(mp3) }
        try? handle?.close()
    }

    func pushPCM(_ data: Data) throws {
        guard !data.isEmpty, data.count.isMultiple(of: 2) else { throw encodingFailure }
        try data.withUnsafeBytes { bytes in
            let samples = bytes.bindMemory(to: Int16.self)
            for start in stride(from: 0, to: samples.count, by: 16384) {
                let n = min(16384, samples.count - start)
                guard let block = AVAudioPCMBuffer(pcmFormat: Self.source, frameCapacity: AVAudioFrameCount(n)) else {
                    throw encodingFailure
                }
                block.frameLength = block.frameCapacity
                let dst = block.floatChannelData![0]
                for i in 0..<n { dst[i] = Float(samples[start + i]) / 32768 }
                try push(block)
            }
        }
    }

    func push(_ block: AVAudioPCMBuffer) throws {
        if let rate { try rate.process(block, send: encode) }
        else { try encode(block) }
    }

    private func encode(_ block: AVAudioPCMBuffer) throws {
        try cancel.check()
        frames += Int(block.frameLength)
        if let file { try file.write(from: block) }
        else if let flac { try flac.write(block) }
        else if let mp3 { try emitMP3(mp3, block) }
        else if let converter { try convert(converter, block) }
    }

    func finish() throws {
        try cancel.check()
        try rate?.process(nil, send: encode)
        guard frames > 0 else { throw encodingFailure }
        if let file { file.close() }
        try flac?.finish()
        if let mp3 { try emitMP3(mp3, nil) }
        if let converter { try convert(converter, nil) }
        if var ogg { try write(ogg.finish(frames: frames)) }
        try handle?.close()
        handle = nil
    }

    private func emitMP3(_ enc: OpaquePointer, _ block: AVAudioPCMBuffer?) throws {
        let n = Int32(block?.frameLength ?? 0)
        let size = n * 5 / 4 + 7200
        var data = Data(count: Int(size))
        let bytes = data.withUnsafeMutableBytes { raw in
            sp_mp3_encode(enc, block?.floatChannelData?[0], n, raw.bindMemory(to: UInt8.self).baseAddress, size)
        }
        guard bytes >= 0 else { throw encodingFailure }
        if bytes > 0 { try write(data.prefix(Int(bytes))) }
        if block == nil, let handle {
            var offset = 0
            let length = data.withUnsafeMutableBytes { raw in
                sp_mp3_patch(enc, raw.bindMemory(to: UInt8.self).baseAddress, raw.count, &offset)
            }
            guard length > 0 else { throw encodingFailure }
            try handle.seek(toOffset: UInt64(offset))
            try handle.write(contentsOf: data.prefix(Int(length)))
        }
    }

    private func convert(_ c: AVAudioConverter, _ block: AVAudioPCMBuffer?) throws {
        let output: AVAudioBuffer
        if ogg != nil {
            output = AVAudioCompressedBuffer(format: c.outputFormat, packetCapacity: 32,
                                              maximumPacketSize: c.maximumOutputPacketSize)
        } else {
            guard let pcm = AVAudioPCMBuffer(pcmFormat: c.outputFormat, frameCapacity: 16384) else { throw encodingFailure }
            output = pcm
        }
        var supplied = false
        while true {
            try cancel.check()
            var error: NSError?
            let status = c.convert(to: output, error: &error) { _, state in
                guard let block else { state.pointee = .endOfStream; return nil }
                if supplied { state.pointee = .noDataNow; return nil }
                supplied = true
                state.pointee = .haveData
                return block
            }
            guard status != .error else { throw encodingFailure }
            if let packets = output as? AVAudioCompressedBuffer {
                var data = Data()
                for i in 0..<Int(packets.packetCount) {
                    guard let info = packets.packetDescriptions?[i] else { throw encodingFailure }
                    let packet = Data(bytes: packets.data.advanced(by: Int(info.mStartOffset)), count: Int(info.mDataByteSize))
                    try ogg?.append(packet, to: &data)
                }
                if !data.isEmpty { try write(data) }
            } else if let pcm = output as? AVAudioPCMBuffer {
                let n = Int(pcm.frameLength)
                if n > 0 {
                    try write(Data(bytes: pcm.int16ChannelData![0], count: n * 2))
                }
            }
            if status != .haveData { break }
        }
    }
}
