import Foundation

extension Project {
    func benchmark() -> RunBenchmark? {
        guard let data = try? Data(contentsOf: result.appendingPathComponent("run.json")),
              let report = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              !report.isEmpty else { return nil }
        return RunBenchmark(self, report)
    }
}

struct RunBenchmark {
    let audioSeconds, totalSeconds: Double
    let rtf, speedMultiplier, tokensPerSecond: Double?
    let startupMS, melMS, encoderMS, crossSetupMS, decodeMS: Double?
    let loadSeconds, generationSeconds, gpuSeconds, gpuJoules: Double?
    let peakBytes, metalBytes: Int64?
    let backend, device: String?
    let aneJobs, metalJobs, chunks, tokens, encoderBatch, decoderBatch: Int?
    let fragments, batchCount, steps, sampleRate: Int?
    let waitMS, gpuWatts, bandwidth: Double?
    let pressureSamples, samples: Int?

    init(_ project: Project, _ report: [String: Any]) {
        func number(_ raw: Any?) -> Double? {
            guard let n = (raw as? NSNumber)?.doubleValue, n.isFinite, n >= 0 else { return nil }
            return n
        }
        func ratio(_ n: Double?, _ d: Double?) -> Double? {
            guard let n, let d, n > 0, d > 0 else { return nil }
            return number(n / d)
        }
        let timing = report["timing_ms"] as? [String: Any]
        let memory = report["memory_bytes"] as? [String: Any]
        let encoder = report["coreml_encoder"] as? [String: Any]
        let pace = report["pace"] as? [String: Any]
        startupMS = number(timing?["startup"])
        melMS = number(timing?["mel"])
        encoderMS = number(timing?["encoder"])
        crossSetupMS = number(timing?["cross_setup"])
        decodeMS = number(timing?["decode"])
        loadSeconds = number(report["load_s"])
        generationSeconds = number(report["generation_s"])
        gpuSeconds = number(report["gpu_s"])
        gpuJoules = number(report["gpu_joules_estimate"])
        tokens = report["emitted_tokens"] as? Int
        tokensPerSecond = ratio(tokens.map(Double.init), decodeMS.map { $0 / 1000 })
        backend = report["backend"] as? String
        if project.kind == .transcribe {
            audioSeconds = number(report["pcm_samples"]).map { $0 / 16000 } ?? project.duration
            totalSeconds = number(timing?["total"]).map { $0 / 1000 } ?? project.elapsed
            rtf = ratio(totalSeconds, audioSeconds)
            speedMultiplier = ratio(audioSeconds, totalSeconds)
            device = report["gpu"] as? String
            peakBytes = memory?["peak_footprint"] as? Int64 ?? memory?["peak_rss"] as? Int64
            metalBytes = memory?["metal_allocated_sampled_peak"] as? Int64
        } else {
            audioSeconds = number(report["audio_s"]) ?? project.duration
            totalSeconds = number(report["total_s"]) ?? project.elapsed
            rtf = number(report["rtf"]) ?? ratio(generationSeconds, audioSeconds)
            speedMultiplier = ratio(1, rtf)
            device = report["device"] as? String
            peakBytes = nil
            metalBytes = report["peak_metal_bytes"] as? Int64
        }
        aneJobs = encoder?["coreml_jobs"] as? Int
        metalJobs = encoder?["metal_jobs"] as? Int
        chunks = report["chunks"] as? Int
        encoderBatch = report["effective_enc_batch"] as? Int
        decoderBatch = report["effective_dec_batch"] as? Int
        fragments = report["fragments"] as? Int
        batchCount = (report["batches"] as? [Any])?.count
        steps = report["steps"] as? Int
        sampleRate = report["sample_rate"] as? Int
        waitMS = number(pace?["wait_ms"])
        gpuWatts = number(pace?["gpu_watts"])
        bandwidth = number(pace?["dcs_gbps"])
        pressureSamples = pace?["pressure_samples"] as? Int
        samples = pace?["samples"] as? Int
    }
}
