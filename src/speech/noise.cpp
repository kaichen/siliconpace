#include "noise.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>

namespace ming {
namespace {

struct Pair { uint32_t x, y; };

// Threefry2x32-20. The two lanes occupy separate halves of the output.
Pair draw(Pair key, uint32_t counter, uint32_t half) {
    constexpr int rotations[] = {13, 15, 26, 6, 17, 29, 16, 24};
    const uint32_t words[] = {key.x, key.y, key.x ^ key.y ^ 0x1bd11bdaU};
    uint32_t x = key.x + counter, y = key.y + counter + half;
    for (int group = 1; group <= 5; ++group) {
        for (int i = 0; i < 4; ++i) {
            x += y;
            y = std::rotl(y, rotations[((group - 1) % 2) * 4 + i]) ^ x;
        }
        x += words[group % 3];
        y += words[(group + 1) % 3] + group;
    }
    return {x, y};
}

uint16_t bf16(float value) {
    auto bits = std::bit_cast<uint32_t>(value);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

uint16_t normal(uint32_t bits) {
    const float u = std::min(float(bits) * 0x1p-32f, 0x1.fffffep-1f);
    const float x = 2 * u - 0x1.fffffep-1f;
    // Winitzki's initial estimate, refined against erfc to retain tail precision.
    const double a = std::abs(double(x));
    const double l = std::log1p(-a * a);
    const double t = 2 / (M_PI * .147) + l / 2;
    double z = std::sqrt(std::sqrt(t * t - l / .147) - t);
    for (int i = 0; i < 2; ++i)
        z += (std::erfc(z) - (1 - a)) * (std::sqrt(M_PI) / 2) * std::exp(z * z);
    // The sampler rounds both erfinv(x) and sqrt(2) before multiplying.
    uint32_t rounded = bf16(std::copysign(float(z), x));
    // On the 2^-24 grid used by the sampler, MLX 0.32.5 GPU's
    // approximate erfinv crosses a BF16 midpoint at these 92 magnitudes.
    // Exhaustive comparison over i / 2^24, i in [0, 2^24), after scaling:
    // +i means round the inverse up one BF16 step, -i means down.
    static constexpr int crossings[] = {
        -810637, -948992, 1755856, 1957256, 2130833, -2203811, -2870903, 2979168,
        3015212, 3284803, 3925984, 4102480, 4137689, 4453169, 4470620, 4861035,
        4895526, 5204319, 5272531, 5340591, 5510062, 5543839, 5678545, 5712120,
        5912708, 5945994, 6045595, 6407462, 6505219, 6537714, 6570163, 6667235,
        6987762, 7082988, 7209274, 7521513, 7737060, 7889466, 7919790, 8249835,
        8338715, 8602389, 8761307, -8989412, -9158091, 9269390, -9324692, -9379759,
        -9434594, -9651577, -9811826, -9917466, -10177360, -10228613, -10279625, -10629877,
        -10678934, -10872703, -11155956, -11248396, -11294243, -11385197, -11564131, -11608246,
        -11782226, -11867732, -11910113, -12035779, 13067886, 13171762, 13438476, 13628836,
        13720956, 13781249, 13840653, 14041650, 14474184, 14617677, -14709413, -15123250,
        -15197486, -15233590, -15303807, -15337936, -15529520, -15588548, -15726153, -15777375,
        16023418, 16288947, -16557039, -16747561,
    };
    int index = int(a * 0x1p24);
    auto it = std::lower_bound(std::begin(crossings), std::end(crossings), index,
                               [](int i, int value) { return std::abs(i) < value; });
    if (it != std::end(crossings) && std::abs(*it) == index)
        rounded += *it > 0 ? 1 : -1;
    return bf16(std::bit_cast<float>(rounded << 16) * 1.4140625f);
}

} // namespace

void Noise::next(uint16_t *dest) {
    Pair left = draw({high, low}, 0, 2), right = draw({high, low}, 1, 2);
    Pair key{left.x, right.x}, samples{left.y, right.y};
    // Skip the single-row sampler's unused zero-temperature SDE draw.
    high = draw(key, 0, 2).x;
    low = draw(key, 1, 2).x;
    for (int i = 0; i < 32; ++i) {
        auto pair = draw(samples, i, 32);
        dest[i] = normal(pair.x);
        dest[i + 32] = normal(pair.y);
    }
}

} // namespace ming
