#include "app_paths.hpp"
#include "ane/encoder.hpp"
#include "audio/chunker.hpp"
#include "audio/mel.hpp"
#include "bench/counters.hpp"
#include "metal/decoder.hpp"
#include "metal/encoder.hpp"
#include "model/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace flash;

namespace {
struct TopTwo {
    size_t first;
    size_t second;
};
TopTwo top_two(std::span<const float> logits) {
    TopTwo result{0, 1};
    if (logits[1] > logits[0]) std::swap(result.first, result.second);
    for (size_t i = 2; i < logits.size(); ++i) {
        if (logits[i] > logits[result.first]) {
            result.second = result.first;
            result.first = i;
        } else if (logits[i] > logits[result.second]) {
            result.second = i;
        }
    }
    return result;
}
}

int main(int argc, char** argv) try {
    @autoreleasepool {
        const bool bench = argc == 5 && std::string_view(argv[4]) == "--benchmark";
        if (argc != 4 && !bench) throw std::runtime_error("usage: forced_prefix GGUF MODEL_DIR WAV [--benchmark]");
        const Cohere model(argv[1]);
        AneEncoder ane(argv[2], sha256_file(argv[1], false).value);
        const Mel mel(model);
        PcmReader audio(argv[3]);
        Chunker chunker(audio, model.rate, model.clip, model.search);
        std::cout << std::setprecision(10);
        if (bench) {
            std::cout << "{\"load_ms\":" << ane.load_ms()
                      << ",\"load_footprint_delta\":" << ane.load_footprint_delta() << "}" << std::endl;
            const auto* gate = app_env("PHASE5_TRACE_GATE");
            size_t i = 0;
            while (const auto chunk = chunker.next()) {
                const auto frames = uint32_t(chunk->samples.size() / model.hop);
                std::vector<float> features(size_t(frames) * model.mels);
                mel.compute(chunk->samples, features);
                if (gate && i == 0) {
                    const auto warmup = ane.predict(features, frames);
                    std::cout << "{\"warmup_ms\":" << warmup.predict_ms << "}" << std::endl;
                    std::ofstream(std::string(gate) + ".ready").put('\n');
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(55);
                    while (!std::filesystem::exists(gate)) {
                        if (std::chrono::steady_clock::now() >= deadline)
                            throw std::runtime_error("Instruments did not start before the trace gate deadline");
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                }
                const auto prediction = ane.predict(features, frames, true);
                std::cout << "{\"chunk\":" << i++ << ",\"frames\":" << frames
                          << ",\"predict_ms\":" << prediction.predict_ms
                          << ",\"convert_ms\":" << prediction.convert_ms
                          << ",\"footprint\":" << prediction.observed_footprint
                          << ",\"padding_absmax\":" << prediction.padded_max << "}" << std::endl;
            }
            if (i != 4) throw std::runtime_error("expected four short sentinel chunks");
            return 0;
        }

        const Device device;
        const Weights weights(device, model.gguf);
        const Pipelines pipes(device, {}, &model, 0, true);
        const Encoder encoder(device, pipes, model, weights, true);
        const Decoder decoder(device, pipes, model, weights, true);
        const Tokenizer tokenizer(model.gguf, model.vocab);
        Arena scratch(device, 480'000'000);
        const auto prompt = tokenizer.prompt("zh", "verbatim");
        size_t chunk_index = 0;
        while (const auto chunk = chunker.next()) {
            const auto frames = uint32_t(chunk->samples.size() / model.hop);
            const auto count = Encoder::time_rows(frames);
            std::vector<float> features(size_t(frames) * model.mels);
            mel.compute(chunk->samples, features);
            const auto prediction = ane.predict(features, frames, true);
            scratch.rewind(0);
            const auto base_cross = decoder.allocate_cross(scratch, count);
            const auto candidate_cross = decoder.allocate_cross(scratch, count);
            const auto mark = scratch.mark();
            const auto encoded = scratch.floats(size_t(count) * model.d);
            const auto temporary = scratch.mark();
            const auto input = scratch.floats(features.size());
            std::memcpy(input.contents(), features.data(), features.size() * sizeof(float));
            encoder.run(scratch, input, encoded, frames, temporary);
            scratch.rewind(temporary);
            decoder.prepare(scratch, encoded, base_cross);
            scratch.rewind(temporary);
            std::memcpy(encoded.contents(), prediction.rows.data(), prediction.rows.size() * sizeof(float));
            decoder.prepare(scratch, encoded, candidate_cross);
            scratch.rewind(mark);

            const auto reference = decoder.run(scratch, base_cross, prompt, 8, 0);
            auto prefix = prompt;
            for (size_t i = 0; i < reference.decisions; ++i) {
                const auto expected = i < reference.ids.size() ? reference.ids[i] : model.eos;
                const auto base = decoder.diagnostic_logits(scratch, base_cross, prefix);
                const auto candidate = decoder.diagnostic_logits(scratch, candidate_cross, prefix);
                const auto a = top_two(base);
                const auto b = top_two(candidate);
                double error = 0;
                for (size_t j = 0; j < base.size(); ++j) {
                    if (!std::isfinite(base[j]) || !std::isfinite(candidate[j]))
                        throw std::runtime_error("nonfinite forced logits");
                    error = std::max(error, std::abs(double(base[j]) - candidate[j]));
                }
                std::cout << "{\"chunk\":" << chunk_index << ",\"frames\":" << frames
                          << ",\"token\":" << i << ",\"expected\":" << expected
                          << ",\"base_argmax\":" << a.first << ",\"candidate_argmax\":" << b.first
                          << ",\"base_margin\":" << base[a.first] - base[a.second]
                          << ",\"candidate_margin\":" << candidate[b.first] - candidate[b.second]
                          << ",\"max_delta\":" << error << ",\"eos\":" << (expected == model.eos ? "true" : "false")
                          << "}" << std::endl;
                prefix.push_back(expected);
            }
            ++chunk_index;
        }
        if (chunk_index != 4) throw std::runtime_error("expected four short sentinel chunks");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "forced-prefix replay: " << e.what() << '\n';
    return 1;
}
