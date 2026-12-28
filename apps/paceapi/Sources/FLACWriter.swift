import AVFoundation
import AudioToolbox

// AVAudioFile defaults to 24-bit FLAC with a 4608-sample block. On short
// utterances its first partial block may never be emitted. Set the block size
// from the actual frame count and preserve the original 16-bit precision.
final class FLACWriter {
    private var file: ExtAudioFileRef?

    init(url: URL, frames: Int) throws {
        var size: UInt32 = 4096
        while size > 16 && Int(size) > frames { size /= 2 }
        var desc = AudioStreamBasicDescription(mSampleRate: 44100, mFormatID: kAudioFormatFLAC,
            mFormatFlags: kAppleLosslessFormatFlag_16BitSourceData, mBytesPerPacket: 0, mFramesPerPacket: size,
            mBytesPerFrame: 0, mChannelsPerFrame: 1, mBitsPerChannel: 0, mReserved: 0)
        guard ExtAudioFileCreateWithURL(url as CFURL, kAudioFileFLACType, &desc, nil,
                AudioFileFlags.eraseFile.rawValue, &file) == noErr, let file else { throw encodingFailure }
        var client = SpeechEncoder.source.streamDescription.pointee
        guard ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat,
                UInt32(MemoryLayout.size(ofValue: client)), &client) == noErr else { throw encodingFailure }
    }

    func write(_ block: AVAudioPCMBuffer) throws {
        guard let file, ExtAudioFileWrite(file, block.frameLength, block.audioBufferList) == noErr else {
            throw encodingFailure
        }
    }

    func finish() throws {
        guard let handle = file else { throw encodingFailure }
        file = nil
        if ExtAudioFileDispose(handle) != noErr { throw encodingFailure }
    }

    deinit { if let file { ExtAudioFileDispose(file) } }
}
