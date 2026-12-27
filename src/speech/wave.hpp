#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ming {

// Each BF16 row contains 1765 log magnitudes followed by 1765 phases.
std::vector<float> reconstruct(const uint16_t *predictions, size_t frames, const uint16_t *window);

} // namespace ming
