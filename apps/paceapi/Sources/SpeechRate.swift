import AVFoundation

// Manual rendering keeps pitch fixed while the generator delivers chunks.
// The engine never opens an audio device. Keep two analysis windows in reserve
// between writes, then drain to the exact requested frame count on completion.
final class SpeechRate {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let pitch = AVAudioUnitTimePitch()
    private let speed: Double
    private let buffer: AVAudioPCMBuffer
    private var received = 0
    private var rendered = 0
    private let window = 2048

    init(speed: Double) throws {
        let format = SpeechEncoder.source
        self.speed = speed
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2048) else { throw encodingFailure }
        self.buffer = buffer
        engine.attach(player)
        engine.attach(pitch)
        pitch.rate = Float(speed)
        if #available(macOS 27.0, *) {
            try engine.connectNode(player, to: pitch, format: format)
            try engine.connectNode(pitch, to: engine.mainMixerNode, format: format)
        } else {
            engine.connect(player, to: pitch, format: format)
            engine.connect(pitch, to: engine.mainMixerNode, format: format)
        }
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: buffer.frameCapacity)
    }

    deinit { engine.stop() }

    func process(_ block: AVAudioPCMBuffer?, send: (AVAudioPCMBuffer) throws -> Void) throws {
        if let block {
            // scheduleBuffer retains its argument. The caller reuses its read buffer.
            let n = block.frameLength
            guard let owned = AVAudioPCMBuffer(pcmFormat: block.format, frameCapacity: n) else { throw encodingFailure }
            owned.frameLength = n
            owned.floatChannelData![0].update(from: block.floatChannelData![0], count: Int(n))
            player.scheduleBuffer(owned)
            // Starting an empty player can insert a silent render quantum.
            // Schedule and prime the first block before starting the engine.
            if received == 0 {
                player.prepare(withFrameCount: n)
                engine.prepare()
                try engine.start()
                if #available(macOS 27.0, *) { try player.playAudio() } else { player.play() }
            }
            received += Int(n)
        }
        let end = block == nil ? Int((Double(received) / speed).rounded())
            : Int(Double(max(0, received - 2 * window)) / speed)
        while rendered < end {
            let n = min(window, end - rendered)
            let status = try engine.renderOffline(AVAudioFrameCount(n), to: buffer)
            guard status == .success, buffer.frameLength == n else { throw encodingFailure }
            try send(buffer)
            rendered += n
        }
    }
}
