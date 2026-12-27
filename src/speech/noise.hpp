#pragma once

#include <cstdint>

namespace ming {

class Noise {
public:
    explicit Noise(uint32_t seed) : low(seed) {}
    void next(uint16_t *dest); // one patch of 64 BF16 samples

private:
    uint32_t high = 0, low;
};

} // namespace ming
