#include "chunker.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace flash {
size_t chunk_length(std::span<const int16_t> samples, size_t limit, size_t context) {
    constexpr size_t win=1600;
    if (samples.size()<=limit) return samples.size();
    const size_t n=std::min(context,limit);
    const size_t lo=limit-n;
    if (n<=win) return std::max<size_t>(1,lo+n/2);
    uint64_t best=UINT64_MAX;
    size_t split=lo;
    for (size_t i=0;i<n-win;i+=win) {
        uint64_t power=0;
        for (auto s : samples.subspan(lo+i,win)) power+=int64_t(s)*s;
        if (power<best) { best=power;split=lo+i; }
    }
    return std::max<size_t>(1,split);
}
size_t chunk_length_s2(std::span<const int16_t> samples, size_t limit, size_t context) {
    constexpr size_t frame = 160; // 10 ms at 16 kHz
    constexpr size_t half = 10;   // 100 ms per side (200 ms symmetric window)
    if (samples.size() <= limit) return samples.size();
    const size_t n = std::min(context, limit);
    const size_t lo = limit - n;
    const size_t frames = n / frame;
    if (frames < 2 * half) return std::max<size_t>(1, lo + n / 2);
    std::vector<uint64_t> pref(frames + 1, 0);
    for (size_t f = 0; f < frames; ++f) {
        uint64_t power = 0;
        for (auto s : samples.subspan(lo + f * frame, frame))
            power += uint64_t(int64_t(s) * s);
        pref[f + 1] = pref[f] + power;
    }
    uint64_t best = UINT64_MAX;
    size_t best_start = half, best_len = 1;
    size_t cur_start = half, cur_len = 0;
    for (size_t j = half; j <= frames - half; ++j) {
        const uint64_t left = pref[j] - pref[j - half];
        const uint64_t right = pref[j + half] - pref[j];
        const uint64_t score = std::max(left, right);
        if (score < best) {
            best = score;
            cur_start = best_start = j;
            cur_len = best_len = 1;
        } else if (score == best) {
            if (!cur_len) cur_start = j;
            ++cur_len;
            if (cur_len > best_len) {
                best_start = cur_start;
                best_len = cur_len;
            }
        } else {
            cur_len = 0;
        }
    }
    return std::max<size_t>(1, lo + (best_start + best_len / 2) * frame);
}
Chunker::Chunker(PcmReader& pcm, uint32_t rate, uint32_t clip, uint32_t search, ChunkerMode mode)
    : pcm_(pcm),limit_(std::max<size_t>(1,size_t(rate)*clip)),
      context_(std::max<size_t>(1,size_t(rate)*search)),mode_(mode),ring_(limit_+1) {}
std::optional<Chunker::Chunk> Chunker::next() {
    if (consumed_) {
        buffered_-=consumed_;
        offset_+=consumed_;
        std::memmove(ring_.data(),ring_.data()+consumed_,buffered_*sizeof(int16_t));
    }
    auto tail=std::span(ring_).subspan(buffered_);
    buffered_+=pcm_.read(tail);
    if (!buffered_) { consumed_=0; return std::nullopt; }
    const auto active = std::span(ring_).first(buffered_);
    consumed_ = mode_ == ChunkerMode::s2
        ? chunk_length_s2(active, limit_, context_)
        : chunk_length(active, limit_, context_);
    if (consumed_>size_t(INT64_MAX-offset_)) throw std::runtime_error("PCM clock overflow");
    return Chunk{{offset_,offset_+int64_t(consumed_)},std::span(ring_).first(consumed_)};
}
}
