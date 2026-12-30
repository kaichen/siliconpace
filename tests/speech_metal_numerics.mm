#include "metal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {
using ming::Activation;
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
                local.linear(op, x, ref, rows, Activation::none);
                local.run(local.gelu, rows * out, {ref});
                local.linear(op, x, got, rows, Activation::gelu);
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
            gpu.linear(op, x, got, rows, Activation::none);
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

int check_short_select_and_refm() {
    setenv("PACESPEECH_DIRECT_MM", "1", 1);
    Metal gpu;
    constexpr u32 dim = 1024;
    Buffer phase = gpu.make(3 * 32 * 4);
    auto *pp = phase.data<float>();
    for (u32 i = 0; i < 3; ++i) {
        for (u32 j = 0; j < 32; ++j) {
            float theta = float(i) * std::exp(-float(j) * std::log(10000.0f) / 32.0f);
            *pp++ = std::cos(theta);
            *pp++ = std::sin(theta);
        }
    }
    struct Case { u32 batch, length, select; };
    for (Case c : {Case{1,2,0}, Case{2,2,0}, Case{4,2,0}, Case{2,3,2}, Case{4,3,2}, Case{8,3,2}}) {
        u32 rows = c.batch * c.length;
        Buffer q = gpu.make(size_t(rows) * dim);
        Buffer k = gpu.make(size_t(rows) * dim);
        Buffer v = gpu.make(size_t(rows) * dim);
        for (size_t i = 0; i < size_t(rows) * dim; ++i) {
            q.data()[i] = bf(next_float(-1.5f, 1.5f));
            k.data()[i] = bf(next_float(-1.5f, 1.5f));
            v.data()[i] = bf(next_float(-1.5f, 1.5f));
        }
        Buffer ref = gpu.make(size_t(rows) * dim);
        Buffer got = gpu.make(size_t(c.batch) * dim + kCanaryElems);
        std::fill_n(got.data(), size_t(c.batch) * dim, kBfNan);
        std::fill_n(got.data() + size_t(c.batch) * dim, kCanaryElems, kBfCanary);
        gpu.begin();
        gpu.activate(gpu.acoustic, {q, k, v, phase, ref});
        gpu.arg(5, c.length);
        gpu.launch(rows * dim / 2);
        gpu.activate(gpu.acousticSelect, {q, k, v, phase, got});
        gpu.arg(5, c.length);
        gpu.arg(6, c.select);
        gpu.launch(c.batch * dim / 2);
        gpu.finish();
        for (u32 b = 0; b < c.batch; ++b) {
            const BF *r = ref.data() + size_t(b * c.length + c.select) * dim;
            const BF *g = got.data() + size_t(b) * dim;
            if (std::memcmp(r, g, dim * sizeof(BF)) != 0) {
                std::fprintf(stderr, "ming_short_select mismatch: batch=%u len=%u sel=%u b=%u\n",
                             c.batch, c.length, c.select, b);
                return 1;
            }
        }
        for (u32 i = 0; i < kCanaryElems; ++i) {
            if (got.data()[size_t(c.batch) * dim + i] != kBfCanary) {
                std::fprintf(stderr, "ming_short_select canary corrupted: batch=%u len=%u i=%u\n",
                             c.batch, c.length, i);
                return 1;
            }
        }
        // Check compactDelta RMS (p.add == 2) matches full-stride RMS slice (p.add == 1).
        Buffer xRef = gpu.make(size_t(rows) * dim);
        Buffer xGot = gpu.make(size_t(rows) * dim);
        Buffer dFull = gpu.make(size_t(rows) * dim);
        Buffer dCompact = gpu.make(size_t(c.batch) * dim);
        Buffer weight = gpu.make(dim);
        for (size_t i = 0; i < size_t(rows) * dim; ++i) {
            BF xv = bf(next_float(-2.0f, 2.0f));
            xRef.data()[i] = xv;
            xGot.data()[i] = xv;
            dFull.data()[i] = bf(next_float(-0.5f, 0.5f));
        }
        for (u32 b = 0; b < c.batch; ++b) {
            std::memcpy(dCompact.data() + size_t(b) * dim,
                        dFull.data() + size_t(b * c.length + c.select) * dim,
                        dim * sizeof(BF));
        }
        for (u32 j = 0; j < dim; ++j) weight.data()[j] = bf(next_float(0.5f, 1.5f));
        Buffer yRef = gpu.make(size_t(c.batch) * dim);
        Buffer yGot = gpu.make(size_t(c.batch) * dim + kCanaryElems);
        std::fill_n(yGot.data(), size_t(c.batch) * dim, kBfNan);
        std::fill_n(yGot.data() + size_t(c.batch) * dim, kCanaryElems, kBfCanary);
        gpu.begin();
        gpu.rms(xRef, weight, yRef, c.batch, dim, dFull, c.length, c.select, false);
        gpu.rms(xGot, weight, yGot, c.batch, dim, dCompact, c.length, c.select, true);
        gpu.finish();
        if (std::memcmp(yRef.data(), yGot.data(), size_t(c.batch) * dim * sizeof(BF)) != 0) {
            std::fprintf(stderr, "compactDelta RMS output mismatch: batch=%u len=%u sel=%u\n",
                         c.batch, c.length, c.select);
            return 1;
        }
        for (u32 b = 0; b < c.batch; ++b) {
            size_t off = size_t(b * c.length + c.select) * dim;
            if (std::memcmp(xRef.data() + off, xGot.data() + off, dim * sizeof(BF)) != 0) {
                std::fprintf(stderr, "compactDelta RMS x-update mismatch: batch=%u len=%u sel=%u b=%u\n",
                             c.batch, c.length, c.select, b);
                return 1;
            }
        }
        for (u32 i = 0; i < kCanaryElems; ++i) {
            if (yGot.data()[size_t(c.batch) * dim + i] != kBfCanary) {
                std::fprintf(stderr, "compactDelta RMS canary corrupted: i=%u\n", i);
                return 1;
            }
        }
    }

    // Check refM rounding isolation: pruned rows (6/8 from 18/24, and 2 from 6) must match
    // the corresponding slice of the unpruned call bit-for-bit.
    std::vector<Buffer> keep;
    constexpr u32 in = 128, out = 64;
    struct RefCase { u32 pruned, full; };
    for (u32 bits : {16u, 8u, 4u}) {
        Linear op = make_linear(gpu, in, out, bits, true, keep);
        for (RefCase rc : {RefCase{1, 2}, RefCase{2, 6}, RefCase{6, 18}, RefCase{8, 24}}) {
            Buffer x = gpu.make(size_t(rc.full) * in);
            for (size_t i = 0; i < size_t(rc.full) * in; ++i)
                x.data()[i] = bf(next_float(-2.0f, 2.0f));
            Buffer yFull = gpu.make(size_t(rc.full) * out);
            Buffer yPruned = gpu.make(size_t(rc.pruned) * out + kCanaryElems);
            std::fill_n(yPruned.data(), size_t(rc.pruned) * out, kBfNan);
            std::fill_n(yPruned.data() + size_t(rc.pruned) * out, kCanaryElems, kBfCanary);
            gpu.begin();
            gpu.linear(op, x, yFull, rc.full, Activation::gelu, 0);
            gpu.linear(op, x, yPruned, rc.pruned, Activation::gelu, rc.full);
            gpu.finish();
            if (std::memcmp(yFull.data(), yPruned.data(), size_t(rc.pruned) * out * sizeof(BF)) != 0) {
                std::fprintf(stderr, "refM isolation mismatch: bits=%u pruned=%u full=%u\n",
                             bits, rc.pruned, rc.full);
                return 1;
            }
            for (u32 i = 0; i < kCanaryElems; ++i) {
                if (yPruned.data()[size_t(rc.pruned) * out + i] != kBfCanary) {
                    std::fprintf(stderr, "refM canary corrupted: bits=%u pruned=%u i=%u\n",
                                 bits, rc.pruned, i);
                    return 1;
                }
            }
        }
    }
    return 0;
}

int check_swiglu_fusion(bool use_direct) {
    constexpr u32 in = 128, out = 64;
    setenv("PACESPEECH_DIRECT_MM", use_direct ? "1" : "0", 1);
    const char *force_fail = std::getenv("SILICONPACE_FORCE_LANE_PROBE_FAIL");
    const bool expect_lane = !(force_fail && std::string_view(force_fail) == "1");
    Metal local;
    if (local.directLaneOk != expect_lane || local.directMM != (use_direct && expect_lane)) {
        std::fprintf(stderr, "Unexpected direct state in SwiGLU test: lane=%d mm=%d\n",
                     int(local.directLaneOk), int(local.directMM));
        return 1;
    }
    std::vector<Buffer> keep;
    for (u32 bits : {16u, 8u, 4u}) {
        for (bool with_bias : {false, true}) {
            Linear gate = make_linear(local, in, out, bits, with_bias, keep);
            Linear up = make_linear(local, in, out, bits, with_bias, keep);
            for (u32 rows : {1u, 6u, 24u, 32u}) {
                Buffer x = local.make(size_t(rows) * in);
                for (size_t i = 0; i < size_t(rows) * in; ++i)
                    x.data()[i] = bf(next_float(-4.0f, 4.0f));
                Buffer ref = local.make(size_t(rows) * out);
                Buffer tmpUp = local.make(size_t(rows) * out);
                Buffer got = local.make(size_t(rows) * out + kCanaryElems);
                std::fill_n(got.data(), size_t(rows) * out, kBfNan);
                std::fill_n(got.data() + size_t(rows) * out, kCanaryElems, kBfCanary);
                local.begin();
                local.linear(gate, x, ref, rows);
                local.linear(up, x, tmpUp, rows);
                local.run(local.swiglu, rows * out, {ref, tmpUp});
                local.linear(gate, x, got, rows);
                local.linear(up, x, got, rows, Activation::swiglu);
                local.finish();
                if (std::memcmp(ref.data(), got.data(), size_t(rows) * out * sizeof(BF)) != 0) {
                    std::fprintf(stderr, "SwiGLU fusion mismatch: bits=%u bias=%d rows=%u direct=%d\n",
                                 bits, int(with_bias), rows, int(use_direct));
                    return 1;
                }
                for (u32 i = 0; i < kCanaryElems; ++i) {
                    if (got.data()[size_t(rows) * out + i] != kBfCanary) {
                        std::fprintf(stderr, "SwiGLU canary corrupted: rows=%u i=%u\n", rows, i);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

int check_archive_and_lifecycle() {
    namespace fs = std::filesystem;
    char tmpl[] = "/tmp/pacespeech-archive-XXXXXX";
    if (!mkdtemp(tmpl)) {
        std::fprintf(stderr, "Failed to create temp cache dir\n");
        return 1;
    }
    fs::path dir(tmpl);
    auto cleanup = [&] {
        unsetenv("PACESPEECH_SHADER_CACHE");
        unsetenv("PACESPEECH_RETAINED_CB");
        std::error_code ec;
        fs::remove_all(dir, ec);
    };
    setenv("PACESPEECH_SHADER_CACHE", dir.c_str(), 1);
    setenv("PACESPEECH_DIRECT_MM", "1", 1);
    unsetenv("PACESPEECH_RETAINED_CB");
    {
        Metal cold;
        if (cold.archiveHits != 0 || !cold.unretainedCB) {
            std::fprintf(stderr, "Cold Metal unexpected state: hits=%zu unretained=%d\n",
                         cold.archiveHits, int(cold.unretainedCB));
            cleanup();
            return 1;
        }
        size_t arcCount = 0;
        for (const auto &entry : fs::directory_iterator(dir))
            if (entry.path().extension() == ".metalarc") ++arcCount;
        if (arcCount != 1) {
            std::fprintf(stderr, "Expected 1 .metalarc file, found %zu\n", arcCount);
            cleanup();
            return 1;
        }
    }
    {
        Metal hot;
        if (hot.archiveHits == 0) {
            std::fprintf(stderr, "Hot Metal had 0 archive hits\n");
            cleanup();
            return 1;
        }
        // Double begin() must throw std::logic_error.
        hot.begin();
        bool threw = false;
        try {
            hot.begin();
        } catch (const std::logic_error &) {
            threw = true;
        }
        hot.finish();
        if (!threw) {
            std::fprintf(stderr, "Double begin() did not throw std::logic_error\n");
            cleanup();
            return 1;
        }
        // Compare default unretainedCB vs explicit retained CB on linear output.
        setenv("PACESPEECH_RETAINED_CB", "1", 1);
        Metal retained;
        if (retained.unretainedCB) {
            std::fprintf(stderr, "PACESPEECH_RETAINED_CB=1 did not disable unretainedCB\n");
            cleanup();
            return 1;
        }
        std::vector<Buffer> keep;
        constexpr u32 in = 128, out = 64, rows = 24;
        Linear op = make_linear(hot, in, out, 8, true, keep);
        Buffer x = hot.make(size_t(rows) * in);
        for (size_t i = 0; i < size_t(rows) * in; ++i)
            x.data()[i] = bf(next_float(-2.0f, 2.0f));
        Buffer yUnret = hot.make(size_t(rows) * out);
        Buffer yRet = retained.make(size_t(rows) * out);
        hot.begin();
        hot.linear(op, x, yUnret, rows, Activation::gelu);
        hot.finish();
        retained.begin();
        retained.linear(op, x, yRet, rows, Activation::gelu);
        retained.finish();
        if (std::memcmp(yUnret.data(), yRet.data(), size_t(rows) * out * sizeof(BF)) != 0) {
            std::fprintf(stderr, "Unretained vs retained CB mismatch\n");
            cleanup();
            return 1;
        }
    }
    // Empty PACESPEECH_SHADER_CACHE disables archive cleanly.
    setenv("PACESPEECH_SHADER_CACHE", "", 1);
    unsetenv("PACESPEECH_RETAINED_CB");
    {
        Metal disabled;
        if (disabled.archiveHits != 0) {
            std::fprintf(stderr, "Disabled cache reported hits=%zu\n", disabled.archiveHits);
            cleanup();
            return 1;
        }
    }
    cleanup();
    return 0;
}
} // namespace

int main() {
    @autoreleasepool {
        if (check_gelu_fusion(true) != 0) return 1;
        if (check_gelu_fusion(false) != 0) return 1;
        if (check_swiglu_fusion(true) != 0) return 1;
        if (check_swiglu_fusion(false) != 0) return 1;
        if (check_small_and_qkv_boundaries() != 0) return 1;
        if (check_short_select_and_refm() != 0) return 1;
        if (check_archive_and_lifecycle() != 0) return 1;
        unsetenv("PACESPEECH_DIRECT_MM");
        std::printf("speech_metal_numerics: OK\n");
        return 0;
    }
}
