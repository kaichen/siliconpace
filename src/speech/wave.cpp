#include "wave.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <new>

namespace ming {
namespace {

constexpr int n = 3528, bins = n / 2 + 1, hop = 882, pad = (n - hop) / 2;
constexpr int logSize = 13, size = 1 << logSize;
static_assert(size >= 2 * n - 1);

float unpack(uint16_t x) {
    return std::bit_cast<float>(uint32_t(x) << 16);
}

float rounded(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u);
}

// 3528 contains two factors of 7, outside vDSP's native FFT sizes.
// Bluestein reduces the inverse transform to one fixed 8192-point convolution.
struct Inverse {
    FFTSetup setup = vDSP_create_fftsetup(logSize, kFFTRadix2);
    float cosine[n], sine[n], real[size]{}, imag[size]{};
    DSPSplitComplex kernel{real, imag};

    Inverse() {
        if (!setup) throw std::bad_alloc();
        for (int i = 0; i < n; ++i) {
            double angle = M_PI * (i * i % (2 * n)) / n;
            cosine[i] = std::cos(angle);
            sine[i] = std::sin(angle);
            real[i] = cosine[i] / (size * n);
            imag[i] = -sine[i] / (size * n);
            if (i) {
                real[size - i] = real[i];
                imag[size - i] = imag[i];
            }
        }
        vDSP_fft_zip(setup, &kernel, 1, logSize, FFT_FORWARD);
    }

    ~Inverse() { vDSP_destroy_fftsetup(setup); }

    void apply(const uint16_t *row, float *result) const {
        float magnitude[bins], phase[bins], c[bins], s[bins];
        for (int i = 0; i < bins; ++i) {
            magnitude[i] = unpack(row[i]);
            phase[i] = unpack(row[i + bins]);
        }
        vvexpf(magnitude, magnitude, &bins);
        vvsincosf(s, c, phase, &bins);
        float re[size]{}, im[size]{};
        for (int i = 0; i < bins; ++i) {
            float mag = std::min(rounded(magnitude[i]), 100.f);
            re[i] = mag * rounded(c[i]);
            im[i] = mag * rounded(s[i]);
        }
        im[0] = im[bins - 1] = 0;
        for (int i = bins; i < n; ++i) {
            re[i] = re[n - i];
            im[i] = -im[n - i];
        }
        for (int i = 0; i < n; ++i) {
            float r = re[i], j = im[i];
            re[i] = r * cosine[i] - j * sine[i];
            im[i] = r * sine[i] + j * cosine[i];
        }
        DSPSplitComplex z{re, im};
        vDSP_fft_zip(setup, &z, 1, logSize, FFT_FORWARD);
        vDSP_zvmul(&z, 1, &kernel, 1, &z, 1, size, 1);
        vDSP_fft_zip(setup, &z, 1, logSize, FFT_INVERSE);
        for (int i = 0; i < n; ++i)
            result[i] = re[i] * cosine[i] - im[i] * sine[i];
    }
};

} // namespace

std::vector<float> reconstruct(const uint16_t *predictions, size_t frames, const uint16_t *window) {
    if (!frames) return {};
    static const Inverse inverse;
    float w[n], frame[n];
    for (int i = 0; i < n; ++i) w[i] = unpack(window[i]);
    std::vector<float> audio(frames * hop + 2 * pad), env(audio.size());
    for (size_t t = 0; t < frames; ++t) {
        inverse.apply(predictions + t * 2 * bins, frame);
        for (int i = 0; i < n; ++i) {
            audio[t * hop + i] += frame[i] * w[i];
            env[t * hop + i] += w[i] * w[i];
        }
    }
    for (size_t i = 0; i < frames * hop; ++i)
        audio[i] = audio[i + pad] / std::max(env[i + pad], 1e-11f);
    audio.resize(frames * hop);

    // Retain 300 ms after the last loud 100 ms block, including partial blocks.
    constexpr size_t block = 44100 / 10;
    size_t end = 0;
    for (size_t i = 0; i < audio.size(); i += block) {
        size_t count = std::min(block, audio.size() - i);
        float sum;
        vDSP_svemg(audio.data() + i, 1, &sum, count);
        if (sum > 1e-3 * count) end = i + block;
    }
    audio.resize(std::min(audio.size(), end + 3 * block));
    return audio;
}

} // namespace ming
