import Foundation
import Darwin

struct TranscriptResult {
    let transcript: [String: Any]
    let timing: [String: Double]
    let aneChunks: Int
    let aneReused: Bool
    let decoderSlots: Int
}

private func freeMemory() -> UInt64 {
    let host = mach_host_self()
    defer { mach_port_deallocate(mach_task_self_, host) }
    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &stats) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            host_statistics64(host, HOST_VM_INFO64, $0, &count)
        }
    }
    return result == KERN_SUCCESS ? UInt64(stats.free_count) * UInt64(vm_page_size) : 0
}

// Estimate pack width from 30 s of usable audio per 35 s Full clip.
// The native scheduler owns the actual device split.
func schedule(_ seconds: Double, ane: Bool, pace: String = "balanced",
              available: UInt64? = nil) -> (ane: Bool, encBatch: Int, decBatch: Int) {
    let slots = max(2, Int(ceil(seconds / 30)))
    guard ane && seconds > 35 else {
        return (false, seconds <= 35 ? 1 : min(8, slots), min(24, slots))
    }
    let pack = slots <= 12 ? min(5, slots - 1) : slots <= 24 ? 2 : 4
    let wide = pace == "max" && slots >= 48 && (available ?? freeMemory()) >= 2 * 1024 * 1024 * 1024
    return (true, pack, wide ? 48 : min(32, slots))
}

final class Engines {
    let translation: Translation
    let decoder: URL
    private let tts: JSONWorker
    private let asr: JSONWorker
    private let pace: String
    private let ane: Bool
    private let required: [URL]
    private let weights: [URL]
    private let checkSpeech: () -> Process

    init(root: URL, asrModel: URL, speechModel: URL, precision: String, pace: String,
         batchSize: String, aneDir: URL?, translateDir: URL? = nil) {
        translation = Translation(root: root, directory: translateDir ?? root.appendingPathComponent("models/tinytranslate"), pace: pace)
        self.pace = pace
        ane = aneDir != nil
        let speech = root.appendingPathComponent("build/pacespeech")
        let transcribe = root.appendingPathComponent("build/pacetranscribe")
        decoder = transcribe
        required = [speech, transcribe, asrModel] + (aneDir.map {
            [$0.appendingPathComponent("encoder-m3500.mlmodelc"), $0.appendingPathComponent("encoder-m3500.json")]
        } ?? [])
        weights = [speechModel.appendingPathComponent("\(precision)/model.safetensors"),
                   speechModel.appendingPathComponent("model.safetensors")]
        func speechProcess(_ command: String) -> Process {
            let p = Process()
            p.currentDirectoryURL = root
            p.executableURL = speech
            p.arguments = [command, "--model", speechModel.path, "--precision", precision,
                           "--batch-size", batchSize, "--pace", pace]
            return p
        }
        checkSpeech = { speechProcess("check") }
        tts = JSONWorker { speechProcess("worker") }
        asr = JSONWorker {
            let p = Process()
            p.currentDirectoryURL = root
            p.executableURL = transcribe
            p.arguments = ["worker", "--model", asrModel.path, "--transcript-mode", "verbatim",
                           "--profile", "throughput", "--pace", pace, "--segments", "--pcm-only"] +
                (aneDir.map { ["--ane-adaptive", "--ane-model-dir", $0.path] } ?? ["--no-ane"])
            return p
        }
    }

    var loaded: Bool { tts.loaded }
    var transcriptionLoaded: Bool { asr.loaded }

    func check(preflight: Bool) throws {
        for file in required where !FileManager.default.isReadableFile(atPath: file.path) {
            throw APIError(500, "Missing \(file.path)")
        }
        guard weights.contains(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw APIError(500, "Missing \(weights[0].path)")
        }
        if preflight {
            let p = checkSpeech()
            p.standardInput = FileHandle.nullDevice
            try launchChild(p).wait()
            guard p.terminationStatus == 0 else { throw APIError(500, "Invalid Ming checkpoint.") }
        }
    }

    func start(_ startup: Cancellation) throws {
        let group = DispatchGroup()
        for worker in [tts, asr] {
            DispatchQueue.global().async(group: group) {
                do { try worker.start(startup) } catch { startup.cancel() }
            }
        }
        group.wait()
        if startup.cancelled {
            close()
            throw APIError(500, "Audio worker failed to initialize.")
        }
    }

    func close() {
        tts.close()
        asr.close()
        translation.close()
    }

    func speech(_ payload: [String: Any], in directory: URL, cancel: Cancellation) throws -> (wav: URL, seconds: Double) {
        try synthesize(payload, in: directory, cancel: cancel, audio: nil)
    }

    func synthesize(_ payload: [String: Any], in directory: URL, cancel: Cancellation,
                    audio: ((Data) throws -> Void)?) throws -> (wav: URL, seconds: Double) {
        let output = directory.appendingPathComponent("result")
        var request = payload
        request["output_dir"] = output.path
        request["stream"] = audio != nil
        let reply = try tts.request(request, cancel: cancel, audio: audio)
        guard reply["status"] as? String == "complete", let seconds = reply["audio_s"] as? Double else {
            if (reply["error"] as? String)?.hasPrefix("Invalid Ming voice name") == true {
                throw APIError(400, "Invalid Ming voice.")
            }
            throw APIError(500, "Speech synthesis failed.")
        }
        return (output.appendingPathComponent("speech.wav"), seconds)
    }

    func transcribe(_ source: (wav: URL, seconds: Double), language: String, in directory: URL,
                    cancel: Cancellation) throws -> TranscriptResult {
        let output = directory.appendingPathComponent("result")
        let plan = schedule(source.seconds, ane: ane, pace: pace)
        let reply = try asr.request(["input": source.wav.path, "output_dir": output.path, "language": language,
                                     "ane": plan.ane, "enc_batch": plan.encBatch, "dec_batch": plan.decBatch],
                                    cancel: cancel)
        let failure = APIError(500, "Transcription failed.")
        guard reply["status"] as? String == "complete" else {
            if (reply["error"] as? String)?.contains("unsupported language:") == true {
                throw APIError(400, "Unsupported language.")
            }
            throw failure
        }
        func read(_ name: String) throws -> Data { try Data(contentsOf: output.appendingPathComponent(name)) }
        let text = String(decoding: try read("transcript.txt"), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let segments = try read("segments.jsonl").split(separator: 10).map { row -> [String: Any] in
            guard let segment = try JSONSerialization.jsonObject(with: row) as? [String: Any],
                  let index = segment["index"] as? Int, let rate = segment["sample_rate_hz"] as? Double, rate > 0,
                  let start = segment["start_sample"] as? Double, let end = segment["end_sample"] as? Double,
                  let text = segment["text"] as? String else { throw failure }
            return ["id": index, "start": start / rate, "end": end / rate, "text": text]
        }
        guard let duration = segments.last?["end"] as? Double,
              let run = try JSONSerialization.jsonObject(with: read("run.json")) as? [String: Any] else { throw failure }
        let core = run["coreml_encoder"] as? [String: Any]
        let timing = run["timing_ms"] as? [String: Any]
        let pacing = run["pace"] as? [String: Any]
        return TranscriptResult(
            transcript: ["text": text, "task": "transcribe", "language": language,
                         "duration": duration, "segments": segments],
            timing: ["startup": timing?["startup"] as? Double ?? 0, "ane_load": core?["load_ms"] as? Double ?? 0,
                     "ane": core?["service_span_ms"] as? Double ?? 0, "wait": pacing?["wait_ms"] as? Double ?? 0],
            aneChunks: core?["coreml_jobs"] as? Int ?? 0, aneReused: core?["reused"] as? Bool ?? false,
            decoderSlots: run["requested_dec_batch"] as? Int ?? 0)
    }
}
