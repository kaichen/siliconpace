#include "noise.hpp"
#include "wave.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

int main() {
    // First two diffusion patches of the published seed-42 BF16 reference.
    const std::array<uint16_t, 8> expected[] = {
        {16017, 49033, 48900, 49064, 15403, 49197, 16272, 49004},
        {16276, 48895, 48997, 15523, 48798, 49075, 48824, 15952},
    };
    ming::Noise noise(42);
    for (const auto &prefix : expected) {
        uint16_t patch[64];
        noise.next(patch);
        if (!std::equal(prefix.begin(), prefix.end(), patch)) {
            std::fprintf(stderr, "Diffusion seed or key advance changed\n");
            return 1;
        }
    }

    // A rectangular window and one distinct frequency per frame give an
    // independent closed-form oracle for the inverse FFT, overlap and crop.
    constexpr int n = 3528, bins = n / 2 + 1, hop = 882, frames = 6;
    std::vector<uint16_t> window(n, 0x3f80); // BF16 one
    std::vector<uint16_t> spectra(frames * bins * 2);
    for (int t = 0; t < frames; ++t) {
        auto *row = spectra.data() + t * bins * 2;
        std::fill_n(row, bins, 0xff80); // log(0)
        row[1 + 37 * t] = 0;           // log(1), zero phase
    }
    auto audio = ming::reconstruct(spectra.data(), frames, window.data());
    if (audio.size() != frames * hop) return 1;
    for (int i = 0; i < frames * hop; ++i) {
        double sum = 0;
        int count = 0;
        for (int t = 0; t < frames; ++t) {
            int j = i + (n - hop) / 2 - t * hop;
            if (j < 0 || j >= n) continue;
            sum += 2 * std::cos(2 * std::numbers::pi * (1 + 37 * t) * j / n) / n;
            ++count;
        }
        if (!(std::abs(audio[i] - sum / count) < 1e-8)) {
            std::fprintf(stderr, "Incorrect ISTFT sample %d\n", i);
            return 1;
        }
    }
}
