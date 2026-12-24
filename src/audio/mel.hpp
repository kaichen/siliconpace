#pragma once
#include "model/cohere.hpp"
#include <array>

namespace flash {
class Mel {
public:
    explicit Mel(const Cohere& model);
    Mel(const Mel&) = delete;
    Mel& operator=(const Mel&) = delete;
    uint32_t compute(std::span<const int16_t> pcm, std::span<float> output,
                     std::span<float> emphasis_workspace={}) const;
private:
    const Cohere& model_;
    std::array<uint16_t,512> bit_reverse_{};
    std::array<float,511> twiddle_re_{},twiddle_im_{};
};
}
