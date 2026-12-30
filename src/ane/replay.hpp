#pragma once
#include "ane/scheduler.hpp"
#include "audio/chunker.hpp"
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace flash {
struct ReplayEntry {
    EncoderJob::Route route = EncoderJob::Route::metal;
    std::optional<int64_t> start_sample;
    std::optional<int64_t> end_sample;
    std::optional<uint32_t> valid_rows;
    std::optional<std::string> chunker;
    std::optional<std::string> pcm_sha256;
};

inline void validate_replay_entry(const ReplayEntry& entry, size_t chunk_index,
                                  ChunkSpan span, uint32_t valid_rows,
                                  std::string_view active_chunker) {
    if (entry.start_sample.has_value() != entry.end_sample.has_value()) {
        throw std::runtime_error(
            "Core ML replay has partial sample span at chunk " + std::to_string(chunk_index));
    }
    const bool has_span = entry.start_sample.has_value() && entry.end_sample.has_value();
    if (!has_span && active_chunker != "legacy") {
        throw std::runtime_error(
            "Core ML replay without sample span requires --chunker legacy at chunk " +
            std::to_string(chunk_index));
    }
    if (entry.chunker && *entry.chunker != active_chunker) {
        throw std::runtime_error(
            "Core ML replay chunker mismatch at chunk " + std::to_string(chunk_index));
    }
    if (entry.start_sample && (*entry.start_sample != span.start || *entry.end_sample != span.end)) {
        throw std::runtime_error(
            "Core ML replay sample span mismatch at chunk " + std::to_string(chunk_index));
    }
    if (entry.valid_rows && *entry.valid_rows != valid_rows) {
        throw std::runtime_error(
            "Core ML replay valid_rows mismatch at chunk " + std::to_string(chunk_index));
    }
}

inline void validate_replay_pcm(const std::vector<ReplayEntry>& entries,
                                std::string_view pcm_sha256) {
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].pcm_sha256 && *entries[i].pcm_sha256 != pcm_sha256) {
            throw std::runtime_error(
                "Core ML replay pcm_sha256 mismatch at chunk " + std::to_string(i));
        }
    }
}
} // namespace flash
