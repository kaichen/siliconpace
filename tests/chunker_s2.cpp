#include "ane/replay.hpp"
#include "audio/chunker.hpp"
#include "bench/counters.hpp"
#include "test.hpp"
#include <vector>

using namespace flash;

int main() {
    constexpr size_t rate = 16000;
    constexpr size_t limit = 35 * rate;
    constexpr size_t context = 5 * rate;
    constexpr size_t lo = limit - context;

    // Audio shorter than or equal to limit is never split.
    CHECK(chunk_length_s2(std::vector<int16_t>(limit, 100), limit, context) == limit);

    // Silence plateau from 31.0s..32.0s inside loud speech: S2 picks plateau midpoint (31.5s).
    std::vector<int16_t> speech(limit + 1000, 8000);
    std::fill(speech.begin() + 31 * rate, speech.begin() + 32 * rate, 0);
    const size_t cut = chunk_length_s2(speech, limit, context);
    // Inside [31.1s, 31.9s], S2 == 0 (longest plateau); midpoint is 31.5s exactly.
    CHECK(cut == 31 * rate + rate / 2);
    CHECK(cut >= lo + 1600 && cut <= limit - 1600);

    // All-silent search region: entire [30.1s, 34.9s] plateau has S2 == 0; midpoint is 32.5s.
    std::vector<int16_t> silent(limit + 1, 0);
    CHECK(chunk_length_s2(silent, limit, context) == 32 * rate + rate / 2);

    // Asymmetric dip: 100 ms silence at 30.4..30.5s bordered by loud speech fails S2,
    // while symmetric 200 ms silence at 33.0..33.2s wins cleanly at 33.1s.
    std::vector<int16_t> asym(limit + 1, 5000);
    std::fill(asym.begin() + 30 * rate + 6400, asym.begin() + 30 * rate + 8000, 0);
    std::fill(asym.begin() + 33 * rate, asym.begin() + 33 * rate + 3200, 0);
    CHECK(chunk_length_s2(asym, limit, context) == 33 * rate + 1600);

    // Short search region (< 200 ms) falls back to midpoint cleanly.
    CHECK(chunk_length_s2(std::vector<int16_t>(limit + 1, 100), limit, 1600) == limit - 800);

    // Replay identity validation checks.
    auto throws = [](auto fn) {
        try {
            fn();
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };

    ReplayEntry legacy_only{.route = EncoderJob::Route::ane};
    validate_replay_entry(legacy_only, 0, {0, 500000}, 400, "legacy");
    CHECK(throws([&] { validate_replay_entry(legacy_only, 0, {0, 500000}, 400, "s2"); }));

    // Historical routing files carry valid_rows without sample spans: allowed
    // only on legacy, rejected on s2 because Encoder::time_rows can collide.
    ReplayEntry valid_rows_only{.route = EncoderJob::Route::ane, .valid_rows = 427};
    validate_replay_entry(valid_rows_only, 0, {0, 545600}, 427, "legacy");
    CHECK(throws([&] { validate_replay_entry(valid_rows_only, 0, {0, 545600}, 427, "s2"); }));
    CHECK(throws([&] { validate_replay_entry(valid_rows_only, 0, {0, 545760}, 428, "legacy"); }));

    // Calling Digest::finish() twice must return the exact same SHA-256.
    Digest d;
    const char payload[] = "siliconpace-replay-digest";
    d.append(payload, sizeof(payload) - 1);
    const auto h1 = d.finish();
    const auto h2 = d.finish();
    CHECK(h1.size() == 64 && h1 == h2);

    ReplayEntry full{
        .route = EncoderJob::Route::metal,
        .start_sample = 0,
        .end_sample = 500000,
        .valid_rows = 391,
        .chunker = std::string("s2"),
        .pcm_sha256 = std::string("abc123"),
    };
    validate_replay_entry(full, 0, {0, 500000}, 391, "s2");
    CHECK(throws([&] { validate_replay_entry(full, 0, {0, 500160}, 391, "s2"); }));
    CHECK(throws([&] { validate_replay_entry(full, 0, {0, 500000}, 392, "s2"); }));
    CHECK(throws([&] { validate_replay_entry(full, 0, {0, 500000}, 391, "legacy"); }));

    ReplayEntry partial{.route = EncoderJob::Route::metal, .start_sample = 0};
    CHECK(throws([&] { validate_replay_entry(partial, 0, {0, 500000}, 391, "legacy"); }));

    validate_replay_pcm({full}, "abc123");
    CHECK(throws([&] { validate_replay_pcm({full}, "deadbeef"); }));
    return 0;
}
