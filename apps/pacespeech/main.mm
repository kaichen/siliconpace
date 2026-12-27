#import <Foundation/Foundation.h>
#include "model.hpp"
#include "prepare.hpp"
#include "scheduler.hpp"
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace {
using namespace ming;
namespace fs = std::filesystem;
using std::string;
using std::runtime_error;
constexpr uint32_t rate = 44100;

NSString *ns(const string &s) {
    return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
}

string utf8(id value, const string &field) {
    if (![value isKindOfClass:NSString.class]) throw runtime_error(field + " must be a string");
    NSString *s = value;
    string result(s.UTF8String, [s lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
    if (result.find('\0') != string::npos) throw runtime_error("Invalid " + field);
    return result;
}

NSString *trim(NSString *s) {
    return [s stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

bool integer(id x) {
    return [x isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)x) != CFBooleanGetTypeID()
        && !CFNumberIsFloatType((__bridge CFNumberRef)x);
}

NSData *json(NSDictionary *data, NSJSONWritingOptions flags = 0) {
    NSData *result = [NSJSONSerialization dataWithJSONObject:data options:flags error:nil];
    if (!result) throw runtime_error("Cannot encode JSON");
    return result;
}

void reply(NSDictionary *data) {
    NSData *bytes = json(data);
    std::cout.write((const char *)bytes.bytes, bytes.length) << std::endl;
}

struct Options {
    fs::path model, cache, output, weights;
    string precision = "q8", pace = "balanced", batch = "auto", text;
    Request request{ "", "", "auto" };
    bool stream = false;
};

Options options(Options o, NSDictionary *fields, bool workerDefaults = false) {
    NSArray *allowed = @[@"id", @"stream", @"text", @"output_dir", @"language", @"voice",
                         @"instruct", @"seed", @"steps", @"batch_size", @"pace"];
    for (NSString *key in fields)
        if (![allowed containsObject:key]) throw runtime_error("Unknown request field: " + utf8(key, "key"));
    auto &r = o.request;
    if (fields[@"stream"]) {
        if (CFGetTypeID((__bridge CFTypeRef)fields[@"stream"]) != CFBooleanGetTypeID())
            throw runtime_error("stream must be a boolean");
        o.stream = [fields[@"stream"] boolValue];
    }
    if (id seed = fields[@"seed"]) {
        if (!integer(seed) || [seed unsignedLongLongValue] > UINT32_MAX)
            throw runtime_error("seed must be an unsigned 32-bit integer");
        r.seed = [seed unsignedIntValue];
    }
    if (id steps = fields[@"steps"]) {
        if (!integer(steps) || [steps longLongValue] < 1 || [steps unsignedLongLongValue] > INT_MAX)
            throw runtime_error("steps must be a positive integer");
        r.steps = [steps intValue];
    }
    if (id batch = fields[@"batch_size"])
        o.batch = utf8(integer(batch) ? [batch stringValue] : batch, "batch_size");
    if (o.batch != "auto" && o.batch != "1" && o.batch != "2" && o.batch != "4")
        throw runtime_error("batch_size must be auto, 1, 2 or 4");
    if (fields[@"pace"]) o.pace = utf8(fields[@"pace"], "pace");
    if (o.pace != "eco" && o.pace != "balanced" && o.pace != "max")
        throw runtime_error("Invalid pace");
    if (workerDefaults) return o;
    o.output = utf8(fields[@"output_dir"], "output_dir");
    if (!trim(fields[@"output_dir"]).length) throw runtime_error("output_dir must be a nonempty string");
    if (!o.output.has_filename()) o.output = o.output.parent_path();
    if (fs::symlink_status(o.output).type() != fs::file_type::not_found)
        throw runtime_error("Output directory already exists: " + o.output.string());
    if (![fields[@"text"] isKindOfClass:NSString.class]) throw runtime_error("text must be a string");
    o.text = utf8(trim(fields[@"text"]), "text");
    if (o.text.empty()) throw runtime_error("Text must not be empty");
    if (id lang = fields[@"language"]) {
        if (![@[@"auto", @"zh", @"en", @"de", @"es", @"fr", @"ko", @"ja"] containsObject:lang])
            throw runtime_error("Invalid language");
        r.language = utf8(lang, "language");
    }
    id voice = fields[@"voice"], instruct = fields[@"instruct"];
    if (voice == NSNull.null) voice = nil;
    if (instruct == NSNull.null) instruct = nil;
    if (voice && instruct) throw runtime_error("Choose either voice or instruct");
    if (voice) r.voice = utf8(voice, "voice");
    else if (instruct) r.instruct = utf8(instruct, "instruct");
    else r.voice = chooseVoice(o.text, r.language);
    if (r.voice.empty() && r.instruct.empty()) throw runtime_error("Empty voice or instruction");
    return o;
}

struct Output {
    fs::path stage;
    std::ofstream wav;
    uint64_t samples = 0, clipped = 0;
    float peak = 0;

    explicit Output(const fs::path &dest) {
        auto parent = fs::absolute(dest).parent_path();
        fs::create_directories(parent);
        string tmp = (parent / ".pacespeech-XXXXXX").string();
        if (!mkdtemp(tmp.data())) throw std::system_error(errno, std::generic_category(), "Create staging directory");
        stage = tmp;
    }

    ~Output() {
        std::error_code ec;
        if (!stage.empty()) fs::remove_all(stage, ec);
    }

    void open() {
        wav.exceptions(std::ios::failbit | std::ios::badbit);
        wav.open(stage / "speech.wav", std::ios::binary);
        wav.seekp(44);
    }

    static std::vector<int16_t> encode(const float *data, size_t size) {
        std::vector<int16_t> pcm(size);
        for (size_t i = 0; i < size; ++i) {
            if (!std::isfinite(data[i])) throw runtime_error("Ming returned invalid audio");
            pcm[i] = int16_t(std::lrintf(std::clamp(data[i], -1.f, 1.f) * 32767.f));
        }
        return pcm;
    }

    void append(const Wave &part, size_t index) {
        if (part.empty()) throw runtime_error("Ming returned empty audio");
        samples += part.size();
        if (samples > (UINT32_MAX - 36) / 2) throw runtime_error("Speech exceeds WAV size limit");
        auto pcm = encode(part.data(), part.size());
        if (std::none_of(pcm.begin(), pcm.end(), [](int16_t x) { return x != 0; }))
            throw runtime_error("Silent audio at fragment " + std::to_string(index + 1));
        for (float x : part) {
            peak = std::max(peak, std::abs(x));
            clipped += std::abs(x) > 1;
        }
        wav.write((const char *)pcm.data(), pcm.size() * 2);
    }

    void publish(const fs::path &dest, NSDictionary *report) {
        // PCM16 mono, little-endian on Apple silicon.
        uint32_t bytes = uint32_t(samples * 2);
        auto word = [&](uint32_t x) { wav.write((const char *)&x, 4); };
        wav.seekp(0);
        wav.write("RIFF", 4); word(36 + bytes);
        wav.write("WAVEfmt ", 8); word(16); word(1 | (1 << 16));
        word(rate); word(rate * 2); word(2 | (16 << 16));
        wav.write("data", 4); word(bytes);
        wav.close();
        if (![json(report, NSJSONWritingPrettyPrinted) writeToFile:ns(stage / "run.json") atomically:NO])
            throw runtime_error("Cannot write run.json");
        if (renamex_np(stage.c_str(), dest.c_str(), RENAME_EXCL))
            throw std::system_error(errno, std::generic_category(), "Cannot publish " + dest.string());
        stage.clear();
    }
};

void emitAudio(id identifier, const float *data, size_t size) {
    auto pcm = Output::encode(data, size);
    for (size_t i = 0; i < size; i += 12288) {
        @autoreleasepool {
            NSData *block = [NSData dataWithBytes:pcm.data() + i length:2 * std::min<size_t>(12288, size - i)];
            reply(@{@"status": @"audio", @"id": identifier, @"sample_rate": @(rate),
                    @"pcm": [block base64EncodedStringWithOptions:0]});
        }
    }
}

NSDictionary *synthesize(const Options &o, Model &model, sp_pace_meter *meter,
                         Clock::time_point start, double load, id identifier) {
    auto fragments = splitText(o.text);
    if (fragments.empty()) throw runtime_error("Text must not be empty");
    Output output(o.output);
    output.open();
    NSString *device = ns(model.device());
    auto bytes = fs::file_size(o.weights);
    bool adaptive = o.batch == "auto";
    BatchPlanner planner(ns(o.cache), @[@1, device, ns(o.precision), @(bytes), @(o.request.steps), ns(o.pace)]);
    NSMutableArray *batches = [NSMutableArray array];
    Emit emit;
    if (o.stream) emit = [identifier](const float *data, size_t size) { emitAudio(identifier, data, size); };
    double gpuStart = model.gpuSeconds();
    Pace pace(meter, o.pace, gpuStart);
    auto begin = Clock::now();
    for (size_t cursor = 0; cursor < fragments.size();) {
        @autoreleasepool {
            int limit = adaptive ? pace.limit() : std::stoi(o.batch);
            int width = planner.choose(fragments, cursor, limit, adaptive);
            Request request = o.request;
            request.seed += uint32_t(cursor);
            auto power = pace.stats.watts;
            auto pressured = pace.stats.pressured;
            bool learn = adaptive && !o.stream && !pace.pressure;
            auto tick = Clock::now();
            auto first = fragments.begin() + cursor;
            auto parts = model.generate({first, first + width}, request, [&] { pace.checkpoint(model.gpuSeconds()); }, emit);
            double seconds = elapsed(tick);
            pace.poll(model.gpuSeconds());
            double interval = pace.stats.watts.time - power.time;
            double watts = interval > 0 ? (pace.stats.watts.sum - power.sum) / interval : 0;
            if (parts.size() != size_t(width)) throw runtime_error("Ming returned an incomplete batch");
            NSMutableArray *lengths = [NSMutableArray array];
            size_t longest = 0;
            for (size_t i = 0; i < parts.size(); ++i) {
                output.append(parts[i], cursor + i);
                [lengths addObject:@(parts[i].size())];
                longest = std::max(longest, parts[i].size());
            }
            if (learn && pressured == pace.stats.pressured) planner.observe(width, seconds * rate / longest, watts);
            [batches addObject:@{@"first_fragment": @(cursor), @"width": @(width), @"seconds": @(seconds),
                                 @"gpu_watts": interval > 0 ? (id)@(watts) : NSNull.null, @"samples": lengths}];
            cursor += width;
        }
    }
    double generation = elapsed(begin), duration = double(output.samples) / rate;
    if (adaptive && !o.stream) planner.save();
    auto power = pace.stats.watts;
    NSDictionary *report = @{
        @"engine": @"PaceSpeech", @"backend": @"Metal", @"device": device,
        @"model": ns(o.model), @"precision": ns(o.precision),
        @"weights": @{@"precision": ns(o.precision), @"weight_bytes": @(bytes), @"source": ns(o.weights.filename()),
                      @"cache_hit": @(o.weights != o.model / "model.safetensors")},
        @"text": ns(o.text), @"language": ns(o.request.language),
        @"voice": o.request.voice.empty() ? (id)NSNull.null : ns(o.request.voice),
        @"instruct": o.request.instruct.empty() ? (id)NSNull.null : ns(o.request.instruct),
        @"seed": @(o.request.seed), @"steps": @(o.request.steps), @"compiled_flow": @NO,
        @"batch_size": ns(o.batch), @"batches": batches, @"fragments": @(fragments.size()),
        @"sample_rate": @(rate), @"samples": @(output.samples), @"audio_s": @(duration),
        @"peak": @(output.peak), @"clipped_samples": @(output.clipped), @"peak_metal_bytes": @(model.peakBytes()),
        @"generation_s": @(generation), @"gpu_s": @(model.gpuSeconds() - gpuStart), @"rtf": @(generation / duration), @"pace": pace.report(),
        @"gpu_joules_estimate": power.time ? (id)@(power.sum / power.time * generation) : NSNull.null,
        @"load_s": @(load), @"total_s": @(elapsed(start)), @"status": @"complete"
    };
    output.publish(o.output, report);
    return report;
}

void serve(const Options &defaults, Model &model, sp_pace_meter *meter, double load) {
    reply(@{@"status": @"ready", @"load_s": @(load), @"compiled_flow": @NO, @"precision": ns(defaults.precision)});
    string line;
    while (std::getline(std::cin, line)) {
        @autoreleasepool {
            id identifier = NSNull.null;
            try {
                NSData *data = [NSData dataWithBytes:line.data() length:line.size()];
                id fields = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                if (![fields isKindOfClass:NSDictionary.class]) throw runtime_error("Expected a JSON object");
                id key = fields[@"id"] ?: NSNull.null;
                if (key != NSNull.null && ![key isKindOfClass:NSString.class] && !integer(key))
                    throw runtime_error("id must be a string or integer");
                identifier = key;
                auto start = Clock::now();
                auto o = options(defaults, fields);
                NSDictionary *report = synthesize(o, model, meter, start, 0., identifier);
                reply(@{@"status": @"complete", @"id": identifier, @"output_dir": ns(o.output),
                        @"audio_s": report[@"audio_s"], @"generation_s": report[@"generation_s"],
                        @"total_s": report[@"total_s"]});
            } catch (const std::exception &e) {
                reply(@{@"status": @"error", @"id": identifier, @"error": ns(e.what()) ?: @"Synthesis failed"});
            }
        }
    }
}

NSString *readText(const string &path) {
    NSData *data = path == "-" ? [NSFileHandle.fileHandleWithStandardInput readDataToEndOfFile]
                               : [NSData dataWithContentsOfFile:ns(path)];
    if (!data) throw runtime_error("Cannot read " + path);
    NSString *s = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    if (!s) throw runtime_error("Input must be UTF-8");
    return [s hasPrefix:@"\ufeff"] ? [s substringFromIndex:1] : s;
}

int run(int argc, char **argv) {
    auto start = Clock::now();
    fs::path root = fs::canonical(NSBundle.mainBundle.executablePath.fileSystemRepresentation).parent_path().parent_path();
    string command = argc > 1 ? argv[1] : "--help";
    if (command == "prepare") return ming::prepare(argc - 1, argv + 1);
    bool worker = command == "worker", check = command == "check";
    Options o;
    o.model = root / "models/ming-3.0-tts-0.5b";
    o.cache = fs::path(NSHomeDirectory().fileSystemRepresentation) / ".cache/siliconpace/pacespeech";
    NSMutableDictionary *fields = [NSMutableDictionary dictionary];
    for (int i = 1; i < argc; ++i) {
        string key = argv[i];
        if (key == "-h" || key == "--help") {
            std::cout << R"(PaceSpeech • native Ming-3.0-tts-0.5B Dense on Metal
pacespeech synthesize (--text TEXT | --input FILE|-) --output-dir NEW_DIRECTORY
                      [--voice NAME | --instruct TEXT] [-l|--language auto|zh|en|de|es|fr|ko|ja]
pacespeech worker     Read JSONL requests from stdin
pacespeech prepare    Install or verify local speech weights
pacespeech check      Validate model shapes and tokenizer offline
Common options: --model DIR --cache-dir DIR --precision q8|q4|bf16 --steps 10 --seed 42
                --pace balanced|eco|max --batch-size auto|1|2|4
                --no-fast-flow (compatibility flag, native Metal has no MLX flow)
)";
            return 0;
        }
        if (i == 1) {
            if (!worker && !check && command != "synthesize") throw runtime_error("Expected synthesize, worker, prepare or check");
            continue;
        }
        if (key == "--no-fast-flow") continue;
        auto equal = key.find('=');
        string value;
        if (equal != string::npos) { value = key.substr(equal + 1); key.resize(equal); }
        else if (++i < argc) value = argv[i];
        else throw runtime_error("Missing value for " + key);
        if (key == "--model") o.model = value;
        else if (key == "--cache-dir") o.cache = value;
        else if (key == "--precision") o.precision = value;
        else if (key == "--steps" || key == "--seed") {
            int64_t n;
            auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
            if (ec != std::errc{} || end != value.data() + value.size()) throw runtime_error("Invalid " + key);
            fields[ns(key.substr(2))] = @(n);
        } else if (key == "--batch-size") fields[@"batch_size"] = ns(value);
        else if (key == "--pace") fields[@"pace"] = ns(value);
        else if (!worker && key == "--output-dir") fields[@"output_dir"] = ns(value);
        else if (!worker && (key == "--language" || key == "-l")) fields[@"language"] = ns(value);
        else if (!worker && (key == "--voice" || key == "--instruct" || key == "--input" || key == "--text"))
            fields[ns(key.substr(2))] = ns(value);
        else throw runtime_error("Unknown argument: " + key);
    }
    if (!worker && !check) {
        if (!!fields[@"input"] == !!fields[@"text"]) throw runtime_error("Choose either --text or --input");
        if (fields[@"input"]) {
            fields[@"text"] = readText(utf8(fields[@"input"], "input"));
            [fields removeObjectForKey:@"input"];
        }
        if (!fields[@"output_dir"]) throw runtime_error("--output-dir is required");
    }
    o = options(o, fields, worker || check);
    if (o.precision != "q8" && o.precision != "q4" && o.precision != "bf16")
        throw runtime_error("Invalid precision");
    if (o.precision != "bf16" && fs::is_regular_file(o.model / o.precision / "model.safetensors"))
        o.model /= o.precision;
    if (!fs::is_regular_file(o.model / "model.safetensors"))
        throw runtime_error("No checkpoint at " + o.model.string() + ". Install weights with SiliconPace or pacespeech prepare.");
    o.model = fs::canonical(o.model);
    auto tick = Clock::now();
    o.weights = weightFile(o.model, o.cache, o.precision);
    if (check) {
        Model::check(o.model, o.precision, o.weights);
        return 0;
    }
    Model model(o.model, o.precision, o.weights);
    double load = elapsed(tick);
    std::unique_ptr<sp_pace_meter, decltype(&sp_pace_destroy)> meter(sp_pace_create(), sp_pace_destroy);
    if (worker) serve(o, model, meter.get(), load);
    else {
        NSDictionary *report = synthesize(o, model, meter.get(), start, load, nil);
        printf("%s · %.2fs audio · %.2fs generation · RTF %.3f\n", (o.output / "speech.wav").c_str(),
               [report[@"audio_s"] doubleValue], [report[@"generation_s"] doubleValue], [report[@"rtf"] doubleValue]);
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        try { return run(argc, argv); }
        catch (const std::exception &e) {
            std::cerr << "pacespeech: " << e.what() << '\n';
            return 1;
        }
    }
}
