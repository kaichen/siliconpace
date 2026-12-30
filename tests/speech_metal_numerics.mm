#include "metal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using ming::BF;
using ming::Buffer;
using ming::Linear;
using ming::Metal;
using ming::bf;
using ming::u32;

uint32_t rng_state = 0x12345678u;
float next_float(float lo = -2.0f, float hi = 2.0f) {
    rng_state = rng_state * 1664525u + 1013904223u;
    float t = float(rng_state >> 8) * 0x1p-24f;
    return lo + (hi - lo) * t;
}

Linear make_linear(const Metal &gpu, u32 in, u32 out, u32 bits, bool with_bias,
                   std::vector<Buffer> &keep) {
    Buffer w;
    if (bits == 16) {
        w = gpu.make(size_t(in) * out);
        for (size_t i = 0; i < size_t(in) * out; ++i) w.data()[i] = bf(next_float(-0.5f, 0.5f));
    } else if (bits == 8) {
        w = gpu.make((size_t(in) * out + 1) / 2);
        auto *p = w.data<uint8_t>();
        for (size_t i = 0; i < size_t(in) * out; ++i) {
            rng_state = rng_state * 1664525u + 1013904223u;
            p[i] = uint8_t(rng_state >> 24);
        }
    } else {
        w = gpu.make((size_t(in) * out / 2 + 1) / 2);
        auto *p = w.data<uint8_t>();
        for (size_t i = 0; i < size_t(in) * out / 2; ++i) {
            rng_state = rng_state * 1664525u + 1013904223u;
            p[i] = uint8_t(rng_state >> 24);
        }
    }
    keep.push_back(w);
    Buffer s{}, z{}, b{};
    if (bits != 16) {
        size_t groups = size_t(out) * (in / 64);
        s = gpu.make(groups);
        z = gpu.make(groups);
        for (size_t i = 0; i < groups; ++i) {
            s.data()[i] = bf(next_float(0.002f, 0.01f));
            z.data()[i] = bf(next_float(-0.5f, 0.5f));
        }
        keep.push_back(s);
        keep.push_back(z);
    }
    if (with_bias) {
        b = gpu.make(out);
        for (u32 i = 0; i < out; ++i) b.data()[i] = bf(next_float(-0.5f, 0.5f));
        keep.push_back(b);
    }
    return Linear{w, s, z, b, in, out, bits};
}

int check_gelu_fusion(Metal &gpu, bool force_staged) {
    constexpr u32 in = 128, out = 64;
    if (force_staged) setenv("PACESPEECH_DIRECT_MM", "0", 1);
    else unsetenv("PACESPEECH_DIRECT_MM");
    Metal local;
    std::vector<Buffer> keep;
    for (u32 bits : {16u, 8u, 4u}) {
        for (bool with_bias : {false, true}) {
            Linear op = make_linear(local, in, out, bits, with_bias, keep);
            for (u32 rows : {1u, 6u, 24u, 32u}) {
                Buffer x = local.make(size_t(rows) * in);
                for (size_t i = 0; i < size_t(rows) * in; ++i)
                    x.data()[i] = bf(next_float(-4.0f, 4.0f));
                Buffer ref = local.make(size_t(rows) * out);
                Buffer got = local.make(size_t(rows) * out);
                local.begin();
                local.linear(op, x, ref, rows, false);
                local.run(local.gelu, rows * out, {ref});
                local.linear(op, x, got, rows, true);
                local.finish();
                if (std::memcmp(ref.data(), got.data(), size_t(rows) * out * sizeof(BF)) != 0) {
                    std::fprintf(stderr, "GELU fusion mismatch: bits=%u bias=%d rows=%u staged=%d\n",
                                 bits, int(with_bias), rows, int(force_staged));
                    return 1;
                }
            }
        }
    }
    (void)gpu;
    return 0;
}
} // namespace

int main() {
    @autoreleasepool {
        Metal gpu;
        if (check_gelu_fusion(gpu, false) != 0) return 1;
        if (check_gelu_fusion(gpu, true) != 0) return 1;
        unsetenv("PACESPEECH_DIRECT_MM");
        std::printf("speech_metal_numerics: OK\n");
        return 0;
    }
}
