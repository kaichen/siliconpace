import CoreFoundation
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
        func numeric(_ raw: Any?) -> NSNumber? {
            guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
            return n
        }
        func number(_ raw: Any?) -> Double? {
            guard let n = numeric(raw)?.doubleValue, n.isFinite, n >= 0 else { return nil }
            return n
        }
        func positiveNumber(_ raw: Any?) -> Double? {
            guard let n = number(raw), n > 0 else { return nil }
            return n
        }
        func count(_ raw: Any?, minimum: Int = 1) -> Int? {
            guard let n = numeric(raw), !CFNumberIsFloatType(n),
                  let value = Int(exactly: n), value >= minimum else { return nil }
            return value
        }
        func bytes(_ raw: Any?) -> Int64? { count(raw).map(Int64.init) }
        func ratio(_ n: Double?, _ d: Double?) -> Double? {
            guard let n, let d, n > 0, d > 0 else { return nil }
            return positiveNumber(n / d)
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
        generationSeconds = positiveNumber(report["generation_s"])
        gpuSeconds = number(report["gpu_s"])
        gpuJoules = number(report["gpu_joules_estimate"])
        tokens = count(report["emitted_tokens"], minimum: 0)
        tokensPerSecond = ratio(tokens.map(Double.init), decodeMS.map { $0 / 1000 })
        backend = report["backend"] as? String
        if project.kind == .transcribe {
            audioSeconds = number(report["pcm_samples"]).map { $0 / 16000 } ?? number(project.duration) ?? 0
            totalSeconds = number(timing?["total"]).map { $0 / 1000 } ?? number(project.elapsed) ?? 0
            rtf = ratio(totalSeconds, audioSeconds)
            speedMultiplier = ratio(audioSeconds, totalSeconds)
            device = report["gpu"] as? String
            peakBytes = bytes(memory?["peak_footprint"]) ?? bytes(memory?["peak_rss"])
            metalBytes = bytes(memory?["metal_allocated_sampled_peak"])
        } else {
            audioSeconds = number(report["audio_s"]) ?? number(project.duration) ?? 0
            totalSeconds = number(report["total_s"]) ?? number(project.elapsed) ?? 0
            rtf = positiveNumber(report["rtf"]) ?? ratio(generationSeconds, audioSeconds)
            speedMultiplier = ratio(1, rtf)
            device = report["device"] as? String
            peakBytes = nil
            metalBytes = bytes(report["peak_metal_bytes"])
        }
        aneJobs = count(encoder?["coreml_jobs"], minimum: 0)
        metalJobs = count(encoder?["metal_jobs"], minimum: 0)
        chunks = count(report["chunks"])
        encoderBatch = count(report["effective_enc_batch"])
        decoderBatch = count(report["effective_dec_batch"])
        fragments = count(report["fragments"])
        batchCount = (report["batches"] as? [Any]).flatMap { $0.isEmpty ? nil : $0.count }
        steps = count(report["steps"])
        sampleRate = count(report["sample_rate"])
        waitMS = number(pace?["wait_ms"])
        gpuWatts = number(pace?["gpu_watts"])
        bandwidth = number(pace?["dcs_gbps"])
        pressureSamples = count(pace?["pressure_samples"], minimum: 0)
        samples = count(pace?["samples"], minimum: 0)
    }
}
