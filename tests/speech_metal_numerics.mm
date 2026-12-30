#include "metal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {
using ming::BF;
using ming::Buffer;
using ming::Linear;
using ming::Metal;
using ming::bf;
using ming::f32;
using ming::u32;

uint32_t rng_state = 0x12345678u;
float next_float(float lo = -2.0f, float hi = 2.0f) {
    rng_state = rng_state * 1664525u + 1013904223u;
    float t = float(rng_state >> 8) * 0x1p-24f;
    return lo + (hi - lo) * t;
}

Linear make_linear(const Metal &gpu, u32 in, u32 out, u32 bits, bool with_bias,
                   std::vector<Buffer> &keep, u32 shift = 0) {
    Buffer w;
    if (bits == 16) {
        w = gpu.make(size_t(in) * out + (shift + 1) / 2);
        auto *dst = reinterpret_cast<BF *>(w.data<uint8_t>() + shift);
        for (size_t i = 0; i < size_t(in) * out; ++i) dst[i] = bf(next_float(-0.5f, 0.5f));
        w.offset = shift;
    } else if (bits == 8) {
        w = gpu.make((size_t(in) * out + shift + 1) / 2);
        auto *p = w.data<uint8_t>() + shift;
        for (size_t i = 0; i < size_t(in) * out; ++i) {
            rng_state = rng_state * 1664525u + 1013904223u;
            p[i] = uint8_t(rng_state >> 24);
        }
        w.offset = shift;
    } else {
        w = gpu.make((size_t(in) * out / 2 + shift + 1) / 2);
        auto *p = w.data<uint8_t>() + shift;
        for (size_t i = 0; i < size_t(in) * out / 2; ++i) {
            rng_state = rng_state * 1664525u + 1013904223u;
            p[i] = uint8_t(rng_state >> 24);
        }
        w.offset = shift;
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

constexpr BF kBfNan = 0x7fc0u;
constexpr BF kBfCanary = 0xdeadu;
constexpr u32 kCanaryElems = 64;

int check_gelu_fusion(bool use_direct) {
    constexpr u32 in = 128, out = 64;
    setenv("PACESPEECH_DIRECT_MM", use_direct ? "1" : "0", 1);
    const char *force_fail = std::getenv("SILICONPACE_FORCE_LANE_PROBE_FAIL");
    const bool expect_lane = !(force_fail && std::string_view(force_fail) == "1");
    Metal local;
    if (local.directLaneOk != expect_lane) {
        std::fprintf(stderr, "Unexpected directLaneOk=%d (expected %d)\n",
                     int(local.directLaneOk), int(expect_lane));
        return 1;
    }
    if (local.directMM != (use_direct && expect_lane)) {
        std::fprintf(stderr, "Unexpected directMM=%d (use_direct=%d expect_lane=%d)\n",
                     int(local.directMM), int(use_direct), int(expect_lane));
        return 1;
    }
    std::vector<Buffer> keep;
    for (u32 bits : {16u, 8u, 4u}) {
        for (bool with_bias : {false, true}) {
            Linear op = make_linear(local, in, out, bits, with_bias, keep);
            for (u32 rows : {1u, 6u, 24u, 32u}) {
                Buffer x = local.make(size_t(rows) * in);
                for (size_t i = 0; i < size_t(rows) * in; ++i)
                    x.data()[i] = bf(next_float(-4.0f, 4.0f));
                Buffer ref = local.make(size_t(rows) * out);
                Buffer got = local.make(size_t(rows) * out + kCanaryElems);
                std::fill_n(got.data(), size_t(rows) * out, kBfNan);
                std::fill_n(got.data() + size_t(rows) * out, kCanaryElems, kBfCanary);
                local.begin();
                local.linear(op, x, ref, rows, false);
                local.run(local.gelu, rows * out, {ref});
                local.linear(op, x, got, rows, true);
                local.finish();
                if (std::memcmp(ref.data(), got.data(), size_t(rows) * out * sizeof(BF)) != 0) {
                    std::fprintf(stderr, "GELU fusion mismatch: bits=%u bias=%d rows=%u direct=%d\n",
                                 bits, int(with_bias), rows, int(use_direct));
                    return 1;
                }
                for (u32 i = 0; i < kCanaryElems; ++i) {
                    if (got.data()[size_t(rows) * out + i] != kBfCanary) {
                        std::fprintf(stderr, "GELU canary corrupted: rows=%u i=%u\n", rows, i);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

int check_small_and_qkv_boundaries() {
    constexpr u32 in = 128, out = 64;
    setenv("PACESPEECH_DIRECT_MM", "1", 1);
    Metal gpu;
    std::vector<Buffer> keep;
    for (u32 bits : {16u, 8u, 4u}) {
        Linear op = make_linear(gpu, in, out, bits, true, keep);
        for (u32 rows : {2u, 8u, 9u, 16u, 17u, 24u}) {
            Buffer x = gpu.make(size_t(rows) * in);
            for (size_t i = 0; i < size_t(rows) * in; ++i)
                x.data()[i] = bf(next_float(-2.0f, 2.0f));
            Buffer got = gpu.make(size_t(rows) * out + kCanaryElems);
            std::fill_n(got.data(), size_t(rows) * out, kBfNan);
            std::fill_n(got.data() + size_t(rows) * out, kCanaryElems, kBfCanary);
            gpu.begin();
            gpu.linear(op, x, got, rows, false);
            gpu.finish();
            for (size_t i = 0; i < size_t(rows) * out; ++i) {
                if (!std::isfinite(f32(got.data()[i]))) {
                    std::fprintf(stderr, "Non-finite output: bits=%u rows=%u i=%zu\n", bits, rows, i);
                    return 1;
                }
            }
            for (u32 i = 0; i < kCanaryElems; ++i) {
                if (got.data()[size_t(rows) * out + i] != kBfCanary) {
                    std::fprintf(stderr, "Boundary canary corrupted: bits=%u rows=%u i=%u\n", bits, rows, i);
                    return 1;
                }
            }
        }
    }
    // Check ming_qkv across all byte offsets mod 4 (0, 1, 2, 3) against linear().
    for (u32 shift : {0u, 1u, 2u, 3u}) {
        Linear lq = make_linear(gpu, in, out, 8, true, keep, shift);
        Linear lk = make_linear(gpu, in, out, 8, true, keep, shift);
        Linear lv = make_linear(gpu, in, out, 8, true, keep, shift);
        for (u32 rows : {3u, 6u, 12u, 24u}) {
            Buffer x = gpu.make(size_t(rows) * in);
            for (size_t i = 0; i < size_t(rows) * in; ++i)
                x.data()[i] = bf(next_float(-2.0f, 2.0f));
            Buffer rq = gpu.make(size_t(rows) * out), rk = gpu.make(size_t(rows) * out), rv = gpu.make(size_t(rows) * out);
            Buffer gq = gpu.make(size_t(rows) * out + kCanaryElems), gk = gpu.make(size_t(rows) * out + kCanaryElems), gv = gpu.make(size_t(rows) * out + kCanaryElems);
            for (auto *buf : {&gq, &gk, &gv}) {
                std::fill_n(buf->data(), size_t(rows) * out, kBfNan);
                std::fill_n(buf->data() + size_t(rows) * out, kCanaryElems, kBfCanary);
            }
            gpu.begin();
            gpu.linear(lq, x, rq, rows);
            gpu.linear(lk, x, rk, rows);
            gpu.linear(lv, x, rv, rows);
            gpu.acousticQKV(lq, lk, lv, x, gq, gk, gv, rows);
            gpu.finish();
            size_t bytes = size_t(rows) * out * sizeof(BF);
            if (std::memcmp(rq.data(), gq.data(), bytes) != 0 ||
                std::memcmp(rk.data(), gk.data(), bytes) != 0 ||
                std::memcmp(rv.data(), gv.data(), bytes) != 0) {
                std::fprintf(stderr, "QKV mismatch: shift=%u rows=%u\n", shift, rows);
                return 1;
            }
            for (auto *buf : {&gq, &gk, &gv}) {
                for (u32 i = 0; i < kCanaryElems; ++i) {
                    if (buf->data()[size_t(rows) * out + i] != kBfCanary) {
                        std::fprintf(stderr, "QKV canary corrupted: shift=%u rows=%u\n", shift, rows);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}
} // namespace

int main() {
    @autoreleasepool {
        if (check_gelu_fusion(true) != 0) return 1;
        if (check_gelu_fusion(false) != 0) return 1;
        if (check_small_and_qkv_boundaries() != 0) return 1;
        unsetenv("PACESPEECH_DIRECT_MM");
        std::printf("speech_metal_numerics: OK\n");
        return 0;
    }
}
