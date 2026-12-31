// Test-only entry point, never linked in the regular bundle.
import AppKit
import AVFoundation
import ScreenCaptureKit
import UniformTypeIdentifiers

@MainActor
enum MacChecks {
    static let environment = ProcessInfo.processInfo.environment
    static let output = Locations.support.appendingPathComponent("Checks")
    static func launch(_ studio: Studio) {
        guard let root = environment["PACE_TEST_ROOT"], root.hasPrefix("/"),
              let scenario = environment["PACE_SCENARIO"] else { return }
        Task {
            do {
                try Locations.mkdir(output)
                try "started".write(to: output.appendingPathComponent(scenario + ".status"), atomically: true, encoding: .utf8)
                try await pause(0.7)
                guard let window = NSApp.windows.first(where: { $0.canBecomeMain && $0.contentView != nil }) else {
                    throw PaceError("Missing main window")
                }
                window.setFrame(NSRect(origin: window.frame.origin, size: NSSize(width: 1080, height: 720)), display: true)
                switch scenario {
                case "layout": try await layout(studio, window)
                case "install": try await install(studio, window)
                case "workflow": try await workflow(studio, window)
                case "retranscribe": try await retranscribe(studio, window)
                case "service": try await service(studio, window)
                case "recovery": try await recovery(studio, window)
                case "batch": try await batch(studio, window)
                case "long": try await longRecording(studio, window)
                default: throw PaceError("Unknown scenario")
                }
                try "passed".write(to: output.appendingPathComponent(scenario + ".status"), atomically: true, encoding: .utf8)
            } catch {
                try? ("failed: " + String(describing: error)).write(to: output.appendingPathComponent(scenario + ".status"),
                                                                   atomically: true, encoding: .utf8)
            }
            studio.alert = nil
            studio.models.problem = nil
            studio.showingSetup = false
            studio.retranscribing = nil
            studio.shutdown()
            NSApp.terminate(nil)
        }
    }

    static func pause(_ sec: Double) async throws { try await Task.sleep(for: .seconds(sec)) }
    static func shot(_ name: String, _ window: NSWindow) async throws {
        try await pause(0.4)
        window.displayIfNeeded()
        let destination = output.appendingPathComponent(name + ".png")
        let content = try await SCShareableContent.currentProcess
        let screen = content.windows.first { Int($0.windowID) == window.windowNumber }
        if let screen {
            let filter = SCContentFilter(desktopIndependentWindow: screen)
            let config = SCStreamConfiguration()
            config.width = Int(window.frame.width * 2)
            config.height = Int(window.frame.height * 2)
            config.showsCursor = false
            config.ignoreShadowsSingleWindow = true
            config.shouldBeOpaque = false
            if let cg = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config) {
                try NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:])!.write(to: destination)
                return
            }
        }
        if let view = window.contentView?.superview, let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
            view.cacheDisplay(in: view.bounds, to: bitmap)
            try bitmap.representation(using: .png, properties: [:])!.write(to: destination)
        } else { throw PaceError("Window capture unavailable") }
    }
    static func layout(_ app: Studio, _ window: NSWindow) async throws {
        if app.models.available.isEmpty {
            try require(!app.showingSetup && app.models.current == nil, "First launch must stay offline")
            app.page = .speech
            try require(app.missingModels == [.speech], "Speech must not fetch ASR")
            app.page = .transcribe
            try require(app.missingModels == [.transcribe], "ASR must not fetch speech")
            app.page = .service
            try require(app.missingModels.count == 2, "An empty server needs both models")
            app.page = .speech
            app.prepareModels()
            try require(app.showingSetup && app.models.current == nil, "Only download after confirmation")
        }
        try await pause(0.65)
        if let sheet = window.attachedSheet { try await shot("setup", sheet) }
        app.showingSetup = false
        try await pause(0.5)
        app.page = .transcribe
        try await shot("transcribe", window)
        app.page = .speech
        try await shot("speech", window)
        app.page = .models
        try await shot("models", window)
        app.page = .service
        try await shot("service", window)
        window.setFrame(NSRect(origin: window.frame.origin, size: NSSize(width: 865, height: 585)), display: true)
        window.appearance = NSAppearance(named: .darkAqua)
        app.page = .speech
        app.voice = "instruct"
        try await shot("speech-small", window)
        app.page = .transcribe
        try await shot("transcribe-dark", window)
    }

    static func until(_ explanation: String, limit: Double = 45, _ ready: () -> Bool) async throws {
        let start = Date()
        while !ready() {
            if Date().timeIntervalSince(start) > limit { throw PaceError("Timeout: " + explanation) }
            try await pause(0.15)
        }
    }
    static func require(_ result: Bool, _ reason: String) throws {
        if !result { throw PaceError(reason) }
    }
    static func install(_ app: Studio, _ window: NSWindow) async throws {
        app.showingSetup = false
        app.page = .models
        let ids = (environment["PACE_CHECK_MODELS"] ?? "nano,q4").split(separator: ",").map(String.init)
        let list = ids.compactMap { id in ModelSpec.all.first { $0.id == id } }
        try require(list.count == ids.count, "Catalog entry missing")
        let library = app.models
        library.begin(list)
        try await pause(0.6)
        try await shot("transferring", window)
        try await until("install models", limit: 900) { library.current == nil }
        try require(library.problem == nil, library.problem ?? "install failed")
        try require(Set(ids).isSubset(of: library.verified), "Unverified model")
        try require(list.allSatisfy { $0.complete(at: $0.folder) }, "Invalid layout")
        try await shot("installed", window)
        for item in list {
            library.begin([item], .verify)
            try await until("offline checksum") { library.current == nil }
            try require(library.verified.contains(item.id), library.problem ?? "checksum failed")
        }
    }

    static func workflow(_ app: Studio, _ window: NSWindow) async throws {
        app.showingSetup = false
        app.page = .transcribe
        app.pace = .balanced
        try await shot("workspace", window)
        app.page = .speech
        try await pause(0.3)
        let file = output.appendingPathComponent("会议通知.txt")
        let sample = "你好，今天下午三点开会。"
        try sample.write(to: file, atomically: true, encoding: .utf8)
        app.draft = ""
        _ = app.drop([NSItemProvider(object: file as NSURL)])
        try await until("text file drop", limit: 4) { app.draft == sample }
        app.draft = ""
        _ = app.drop([NSItemProvider(object: sample as NSString)])
        try await until("plain text drop", limit: 4) { app.draft == sample }
        app.spokenLanguage = "zh"
        app.voice = "灵小柔"
        app.pace = .eco
        try require(app.ready, "Speech controls disabled")
        app.start()
        try await shot("speech-busy", window)
        try await until("speech", limit: 120) { app.job == nil }
        try require(app.alert == nil, app.alert ?? "speech failure")
        guard let speech = app.recentSpeech else { throw PaceError("Missing speech result") }
        try require(Locations.size(speech.output) > 44100 && speech.pace == .eco, "Invalid WAV")
        try await shot("speech-ready", window)
        guard let metrics = speech.benchmark(), metrics.rtf != nil, metrics.speedMultiplier != nil,
              metrics.totalSeconds > 0, metrics.generationSeconds != nil, metrics.metalBytes != nil,
              metrics.batchCount != nil else { throw PaceError("Missing speech metrics") }
        app.page = .project(speech.id)
        app.benchmarkProjectID = speech.id
        try await shot("speech-benchmark", window)
        let player = Playback()
        player.load(speech.output)
        try await until("waveform") { !player.levels.isEmpty || player.unavailable }
        try require(!player.unavailable && player.levels.max() ?? 0 > 0.8, "Empty waveform")
        player.seek(player.duration / 2)
        try require(player.position > 0.3, "Seek failed")
        player.stop()
        app.page = .models
        _ = app.drop([NSItemProvider(object: speech.output as NSURL)])
        try await until("audio drop", limit: 4) { app.files.first?.url == speech.output }
        try require(app.page == .transcribe && app.ready, "Wrong drop route")
        app.asrLanguage = "zh"
        app.pace = .balanced
        try await shot("queue", window)
        app.start()
        try await until("ASR", limit: 120) { app.job == nil }
        guard let item = app.selected, item.kind == .transcribe else {
            throw PaceError(app.alert ?? "Missing transcript")
        }
        try require(!item.text().isEmpty && !item.segments().isEmpty, "Empty transcript")
        try require(Project.readAll().contains(item) && item.duration > 0.1, "Project not persisted")
        try await shot("result", window)
        app.page = .speech
        window.setFrame(NSRect(origin: window.frame.origin, size: NSSize(width: 865, height: 585)), display: true)
        app.voice = "instruct"
        try require(app.speechSettingsChanged, "An older voice was presented as current")
        try await shot("compact-result", window)
        let wav = output.appendingPathComponent("export.wav")
        let txt = output.appendingPathComponent("export.txt")
        try app.saveOutput(speech, to: wav)
        try app.saveOutput(item, to: txt)
        let exportAudio = try Data(contentsOf: wav)
        let exportText = try Data(contentsOf: txt)
        try require(exportAudio == (try Data(contentsOf: speech.output)), "Changed WAV")
        try require(exportText == (try Data(contentsOf: item.output)), "Changed transcript")
        let savedCount = app.projects.count
        app.voice = "灵小柔"
        app.start()
        try await pause(0.15)
        app.stop()
        try await until("cancel local speech") { app.job == nil }
        try require(app.projects.count == savedCount && app.draft == sample && app.alert == nil,
                    "Cancelled job changed the draft or saved an incomplete result")
        app.draft = "保留已有文稿"
        app.newProject()
        try require(app.confirmClearDraft && app.draft == "保留已有文稿", "New project erased an unfinished draft")
        app.confirmClearDraft = false
        app.sendToSpeech(item)
        try require(app.handoff == item && app.draft == "保留已有文稿", "Overwrote an existing draft")
        app.handoff = nil
        app.draft = item.text().trimmingCharacters(in: .whitespacesAndNewlines)
        app.sendToSpeech(item)
        try require(app.draft == item.text().trimmingCharacters(in: .whitespacesAndNewlines), "Duplicated project text")
        try item.text().write(to: output.appendingPathComponent("transcript.txt"), atomically: true, encoding: .utf8)
    }

    static func shortAudio() throws -> URL {
        if let path = environment["PACE_TEST_SHORT"] { return URL(fileURLWithPath: path) }
        guard let url = Locations.project?.appendingPathComponent("data/zh_2m.wav") else {
            throw PaceError("Missing audio fixture")
        }
        let source = try AVAudioFile(forReading: url)
        let format = source.processingFormat
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(format.sampleRate * 4))
        else { throw PaceError("Cannot allocate audio buffer") }
        try source.read(into: buffer, frameCount: buffer.frameCapacity)
        let clip = output.appendingPathComponent("short.wav")
        try AVAudioFile(forWriting: clip, settings: source.fileFormat.settings).write(from: buffer)
        return clip
    }

    static func retranscribe(_ app: Studio, _ window: NSWindow) async throws {
        let clip = try shortAudio()
        app.page = .transcribe
        app.models.recognition = "nano"
        app.pace = .eco
        app.clean = false
        app.receive([clip])
        app.start()
        try await until("initial ASR", limit: 120) { app.job == nil }
        guard let first = app.selected, first.modelID == "nano", first.pace == .eco, first.clean == false,
              let target = app.models.installed(.transcribe).first(where: { $0.id == "full" })
                ?? app.models.selected(.transcribe) else { throw PaceError(app.alert ?? "Missing initial project") }
        let originalText = first.text()
        let before = app.projects
        let queue = [Media(url: clip), Media(url: output.appendingPathComponent("export.wav"))]
        app.files = queue
        app.pace = .balanced
        app.models.recognition = "nano"
        app.asrLanguage = "en"
        app.clean = false
        func checkWorkspace() throws {
            try require(app.files == queue && app.pace == .balanced && app.models.recognition == "nano"
                        && app.asrLanguage == "en" && !app.clean, "Changed workspace")
        }

        window.appearance = NSAppearance(named: .aqua)
        app.page = .transcribe
        try require(app.ready, "Expected a runnable workspace before opening sheets")
        app.showingSetup = true
        app.start()
        try require(app.job == nil && !app.ready, "Workspace started behind setup")
        app.showingSetup = false
        app.requestRetranscribe(first)
        app.start()
        try require(app.retranscribing == first && !app.ready && app.job == nil, "Workspace started behind sheet")
        app.page = .project(first.id)
        try await until("retranscribe sheet", limit: 5) { window.attachedSheet != nil }
        guard let sheet = window.attachedSheet else { throw PaceError("Missing sheet") }
        sheet.appearance = NSAppearance(named: .aqua)
        try await shot("retranscribe-sheet", sheet)
        sheet.appearance = NSAppearance(named: .darkAqua)
        try await shot("retranscribe-sheet-dark", sheet)
        app.retranscribe(first, model: target, pace: .max, language: "zh", clean: true)
        try require(app.inUse(target) && app.job?.sourceProjectID == first.id, "Wrong active job")
        try checkWorkspace()
        try await shot("retranscribe-progress", window)
        try await until("retranscription", limit: 120) { app.job == nil }
        guard let second = app.projects.first, app.selected?.id == second.id, second.id != first.id,
              app.projects.dropFirst().elementsEqual(before), second.original == clip, second.language == "zh",
              second.pace == .max, second.model == target.name, second.modelID == target.id, second.clean == true,
              !second.text().isEmpty, !second.segments().isEmpty, Project.readAll().contains(second)
        else { throw PaceError(app.alert ?? "Wrong re-transcription result") }
        try checkWorkspace()
        guard let run = second.benchmark(), run.rtf != nil, run.speedMultiplier != nil, run.totalSeconds > 0,
              run.decodeMS != nil, run.peakBytes != nil, run.tokensPerSecond != nil
        else { throw PaceError("Missing ASR metrics") }
        let sparse = RunBenchmark(second, ["timing_ms": ["total": 0, "decode": 0], "pcm_samples": 0,
                                           "pace": ["gpu_watts": NSNull(), "dcs_gbps": NSNull()]])
        try require(sparse.speedMultiplier == nil && sparse.rtf == nil && sparse.tokensPerSecond == nil
                    && sparse.gpuWatts == nil && sparse.bandwidth == nil, "Invalid benchmark fallback")
        let malformed = """
        {"timing_ms":{"startup":true,"decode":false},"memory_bytes":{"peak_footprint":0,"peak_rss":4096,
         "metal_allocated_sampled_peak":0},"chunks":true,"effective_enc_batch":1.0,"effective_dec_batch":-1,
         "emitted_tokens":false,"coreml_encoder":{"coreml_jobs":0,"metal_jobs":1},
         "pace":{"pressure_samples":-1,"samples":2.5,"wait_ms":0,"gpu_watts":1}}
        """
        guard let report = try JSONSerialization.jsonObject(with: Data(malformed.utf8)) as? [String: Any]
        else { throw PaceError("Invalid benchmark fixture") }
        let parsed = RunBenchmark(second, report)
        try require(parsed.startupMS == nil && parsed.decodeMS == nil && parsed.chunks == nil && parsed.tokens == nil
                    && parsed.encoderBatch == nil && parsed.decoderBatch == nil && parsed.pressureSamples == nil
                    && parsed.samples == nil, "Accepted booleans or invalid counters")
        try require(parsed.aneJobs == 0 && parsed.metalJobs == 1 && parsed.waitMS == 0 && parsed.gpuWatts == 1
                    && parsed.peakBytes == 4096 && parsed.metalBytes == nil, "Lost valid numbers or RSS fallback")
        let speech = Project(id: UUID(), kind: .speech, title: "QA", date: Date(), original: nil, model: "q4",
                             language: "zh", pace: .eco, duration: 4, elapsed: 2, voice: nil, aneJobs: nil,
                             modelID: "q4", clean: nil)
        let fallback = RunBenchmark(speech, ["rtf": 0, "generation_s": 1, "audio_s": 4, "peak_metal_bytes": true])
        try require(fallback.rtf == 0.25 && fallback.speedMultiplier == 4 && fallback.metalBytes == nil,
                    "Invalid speech RTF or memory fallback")
        let empty = RunBenchmark(speech, ["generation_s": 0, "steps": 0, "batches": [], "peak_metal_bytes": -1])
        try require(empty.generationSeconds == nil && empty.rtf == nil && empty.steps == nil
                    && empty.batchCount == nil && empty.metalBytes == nil, "Displayed invalid speech metrics")
        try await shot("retranscribe-result", window)
        app.benchmarkProjectID = second.id
        try await shot("retranscribe-benchmark", window)
        window.setFrame(NSRect(origin: window.frame.origin, size: NSSize(width: 865, height: 585)), display: true)
        window.appearance = NSAppearance(named: .darkAqua)
        try await shot("retranscribe-benchmark-small", window)
        app.benchmarkProjectID = nil
        try await shot("retranscribe-result-small", window)
        app.page = .recent
        try await shot("retranscribe-recent", window)

        let fm = FileManager.default
        let folders = try Set(fm.contentsOfDirectory(atPath: Locations.jobs.path))
        app.page = .project(first.id)
        app.retranscribe(first, model: target, pace: .max, language: "zh", clean: true)
        try await pause(0.05)
        app.stop()
        try await until("cancel retranscription") { app.job == nil }
        try require(app.message == "已取消重新转录" && app.projects == [second] + before && app.alert == nil
                    && first.text() == originalText && Project.readAll().contains(first), "Cancellation changed history")
        try require(try Set(fm.contentsOfDirectory(atPath: Locations.jobs.path)) == folders, "Partial project left behind")
        try checkWorkspace()

        app.page = .recent
        app.retranscribe(first, model: target, pace: .balanced, language: "zh", clean: false)
        try await until("background retranscription", limit: 120) { app.job == nil }
        try require(app.page == .recent && app.message == "重新转录完成 · 已存入最近项目"
                    && app.projects.count == before.count + 2, "Background completion changed pages")
        try checkWorkspace()

        guard var old = try JSONSerialization.jsonObject(with: JSONEncoder().encode(second)) as? [String: Any]
        else { throw PaceError("Missing project metadata") }
        old["modelID"] = nil
        old["clean"] = nil
        old["original"] = output.appendingPathComponent("missing.wav").absoluteString
        let legacy = try JSONDecoder().decode(Project.self, from: JSONSerialization.data(withJSONObject: old))
        try require(legacy.resolvedModelID() == target.id && legacy.inferredClean(), "Legacy settings lost")
        app.retranscribe(legacy, model: target, pace: .max, language: "zh", clean: true)
        try require(app.job == nil && app.alert == "原音频文件不存在或已移动，无法重新转录。", "Missing source accepted")
    }

    static func service(_ app: Studio, _ window: NSWindow) async throws {
        app.showingSetup = false
        app.page = .service
        let api = app.service
        let originalPort = api.port
        defer { UserDefaults.standard.set(originalPort, forKey: "servicePort") }
        api.port = "0"
        try require(api.config(app.models, .balanced, false) == nil, "Invalid port accepted")
        api.port = String(Int.random(in: 32000...47000))
        app.pace = .eco
        app.useANE = false
        api.start(app.models, app.pace, false)
        try await shot("starting", window)
        try await until("service readiness", limit: 160) { api.ready || api.state == .failed }
        guard api.ready && api.loaded, let config = api.active else { throw PaceError(api.error ?? "Workers not loaded") }
        try require(app.models.selected(.transcribe).map(app.inUse) == true, "Active ASR is removable")
        try require(app.models.selected(.speech).map(app.inUse) == true, "Active TTS is removable")
        try await shot("running", window)
        let key = try String(contentsOf: Locations.key, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        try require(key.count >= 32, "Missing local API key")
        func request(_ route: String, _ payload: Data?, _ mime: String, auth: Bool = true) async throws -> Data {
            var req = URLRequest(url: URL(string: config.base + route)!)
            req.timeoutInterval = 100
            if auth { req.setValue("Bearer " + key, forHTTPHeaderField: "Authorization") }
            if let payload {
                req.httpMethod = "POST"
                req.httpBody = payload
                req.setValue(mime, forHTTPHeaderField: "Content-Type")
            }
            let (data, response) = try await URLSession.shared.data(for: req)
            let status = (response as? HTTPURLResponse)?.statusCode
            try require(status == (auth ? 200 : 401), "Unexpected HTTP \(status ?? -1) for \(route)")
            return data
        }
        _ = try await request("/v1/models", nil, "", auth: false)
        _ = try await request("/v1/models", nil, "")
        let json = try JSONSerialization.data(withJSONObject: ["model": "pacespeech",
            "input": "你好，今天下午三点开会。", "voice": "灵小柔", "language": "zh", "response_format": "wav"])
        let audio = try await request("/v1/audio/speech", json, "application/json")
        try require(audio.starts(with: Data("RIFF".utf8)), "Missing WAV response")
        let boundary = UUID().uuidString
        var body = Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\npacetranscribe\r\n--\(boundary)\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nzh\r\n--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n".utf8)
        body.append(audio)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        let response = try await request("/v1/audio/transcriptions", body, "multipart/form-data; boundary=" + boundary)
        try response.write(to: output.appendingPathComponent("api-transcript.json"))
        let jsonBody = try JSONSerialization.jsonObject(with: response) as? [String: Any]
        try require((jsonBody?["text"] as? String)?.isEmpty == false, "Empty HTTP transcript")
        let other = LocalService()
        other.port = api.port
        other.start(app.models, .balanced, false)
        try require(other.state == .failed && !other.isActive, "An occupied port started another pair of workers")
        _ = try await request("/v1/models", nil, "")
        app.pace = .max
        try await shot("needs-restart", window)
        api.restart(app.models, app.pace, false)
        try require(api.restartPending || api.state == .stopping, "Restart request was lost")
        app.page = .models
        try await until("restart away from service page", limit: 140) {
            (api.ready && api.active?.pace == .max) || api.state == .failed
        }
        try require(api.ready && api.active?.pace == .max, api.error ?? "Restart failed")
        app.page = .service
        try await shot("restarted", window)
        _ = try await request("/v1/models", nil, "")
        api.stop()
        try await until("service stop") { !api.isActive }
        try require(api.state == .stopped, "Service not stopped")
        try await shot("stopped", window)
    }

    static func recovery(_ app: Studio, _ window: NSWindow) async throws {
        app.showingSetup = false
        app.page = .models
        guard let item = ModelSpec.all.first(where: { $0.id == "nano" }), !Locations.exists(item.folder),
              !Locations.exists(item.staging), environment["PACE_IGNORE_EXISTING"] == "1" else {
            throw PaceError("Use an empty test directory with PACE_IGNORE_EXISTING=1")
        }
        let library = app.models
        library.begin([item])
        try await until("some bytes", limit: 150) { library.completedBytes > 2_000_000 || library.current == nil }
        library.cancel()
        try await until("stop download") { library.current == nil }
        let amount = library.partial[item.id] ?? 0
        try require(amount > 0 && amount < item.bytes && !library.available.contains(item.id),
                    library.problem ?? "Partial file must stay outside the model library")
        try await shot("resume", window)
        library.begin([item])
        try await until("resume file", limit: 300) { library.current == nil }
        try require(library.verified.contains(item.id), library.problem ?? "Bad resumed file")
        let safeCopy = output.appendingPathComponent("copy.gguf")
        try FileManager.default.copyItem(at: item.input, to: safeCopy)
        defer { try? FileManager.default.removeItem(at: safeCopy) }
        // Only mutate a newly downloaded file in the empty, isolated test library.
        let handle = try FileHandle(forWritingTo: item.input)
        try handle.write(contentsOf: Data([0]))
        try handle.close()
        library.begin([item], .verify)
        try await until("detect corruption") { library.current == nil }
        try require(library.damaged.contains(item.id) && !library.available.contains(item.id), "Bad file still selectable")
        library.problem = nil
        try await shot("damaged", window)
        library.begin([item], .load(safeCopy))
        try await until("recover") { library.current == nil }
        try require(library.verified.contains(item.id) && library.available.contains(item.id)
                    && !Locations.exists(item.rejected), library.problem ?? "Import could not repair an invalid model")
        try await Weights.check(item.files[0], at: item.input)
        try await Weights.check(item.files[0], at: safeCopy)
        try "paused=\(amount) total=\(item.bytes) verified=true repaired=true".write(
            to: output.appendingPathComponent("recovery.txt"), atomically: true, encoding: .utf8)
        try await shot("repaired", window)
    }

    static func batch(_ app: Studio, _ window: NSWindow) async throws {
        app.showingSetup = false
        guard let path = environment["PACE_TEST_AUDIO"], let shortPath = environment["PACE_TEST_SHORT"] else {
            throw PaceError("Specify the two audio fixtures")
        }
        let long = URL(fileURLWithPath: path)
        let short = URL(fileURLWithPath: shortPath)
        let count = app.projects.count
        app.receive([short, long, short])
        app.asrLanguage = "zh"
        app.pace = .max
        app.useANE = true
        try await until("audio metadata") { app.files.count == 2 && app.files.allSatisfy { $0.duration > 0 } }
        try await shot("batch", window)
        app.start()
        try await until("two transcriptions", limit: 200) { app.job == nil }
        try require(app.alert == nil && app.projects.count == count + 2 && app.files.isEmpty,
                    app.alert ?? "Missing batch results")
        try require(app.projects.prefix(2).allSatisfy { !$0.text().isEmpty && $0.pace == .max },
                    "Missing text or wrong pace")
        guard let result = app.selected else { throw PaceError("No result selected") }
        try require(result.original == long && result.segments().count > 1, "Missing segments")
        try await shot("long-result", window)
        app.page = .recent
        try await shot("history", window)
    }

    static func longRecording(_ app: Studio, _ window: NSWindow) async throws {
        guard let path = environment["PACE_TEST_AUDIO"], app.models.selected(.transcribe)?.id == "full" else {
            throw PaceError("Set PACE_TEST_AUDIO and install Full Q8")
        }
        app.showingSetup = false
        app.page = .transcribe
        app.asrLanguage = "zh"
        app.useANE = true
        app.pace = .balanced
        let file = URL(fileURLWithPath: path)
        app.receive([file])
        // No wait for AVFoundation metadata, just like an immediate Cmd-Return.
        app.start()
        try require(app.job != nil, "Immediate start was ignored")
        try await shot("long-busy", window)
        try await until("long transcription", limit: 360) { app.job == nil }
        guard let result = app.selected else { throw PaceError(app.alert ?? "Missing long result") }
        try require(result.original == file && result.duration > 60 && result.pace == .balanced, "Wrong run")
        try require(result.segments().count > 1, "Missing segments")
        if let full = app.models.selected(.transcribe), Accelerator.cache(for: full) != nil, result.duration > 900 {
            try require((result.aneJobs ?? 0) > 0, "Long recording did not reach the ANE")
        }
        try await shot("long-finished", window)
        try result.id.uuidString.write(to: output.appendingPathComponent("long-project.txt"), atomically: true, encoding: .utf8)
    }
}
