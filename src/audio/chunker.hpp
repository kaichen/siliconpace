#pragma once
#include "pcm.hpp"
#include <optional>
#include <vector>

namespace flash {
enum class ChunkerMode { legacy, s2 };
struct ChunkSpan { int64_t start, end; };
size_t chunk_length(std::span<const int16_t> samples, size_t limit, size_t context);
size_t chunk_length_s2(std::span<const int16_t> samples, size_t limit, size_t context);
class Chunker {
public:
    Chunker(PcmReader& pcm, uint32_t rate, uint32_t clip, uint32_t search,
            ChunkerMode mode = ChunkerMode::legacy);
    struct Chunk { ChunkSpan span; std::span<const int16_t> samples; };
    std::optional<Chunk> next();
    // A short read fills the ring only up to EOF, including the last returned chunk.
    bool exhausted() const {return buffered_ && consumed_==buffered_;}
private:
    PcmReader& pcm_;
    size_t limit_, context_, buffered_=0, consumed_=0;
    int64_t offset_=0;
    ChunkerMode mode_;
    std::vector<int16_t> ring_;
};
}
