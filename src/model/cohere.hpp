#pragma once
#include "gguf.hpp"
#include <array>

namespace flash {
struct Matrix {
    const Tensor* tensor = nullptr;
    uint32_t first = 0, rows = 0;
};
struct FeedForward {
    const Tensor *norm, *gate_bias, *up_bias, *down_bias;
    Matrix gate, up, down;
    uint32_t up_bias_first = 0;
};
struct EncoderLayer {
    FeedForward ff1, ff2;
    const Tensor *attn_norm, *q_norm, *k_norm, *attn_bias, *conv_norm, *pw1_bias, *pw2_bias;
    Matrix q, k, v, out, pw1, pw2;
};
struct DecoderLayer {
    const Tensor *self_norm, *cross_norm, *q_norm, *k_norm, *cq_norm, *ck_norm;
    Matrix q, k, v, out, cq, ck, cv, co;
    FeedForward ff;
};
struct Cohere {
    explicit Cohere(const std::filesystem::path& path);
    Gguf gguf;
    uint32_t d, f, h, head, conv_kernel, channels;
    uint32_t e, u, q_heads, kv_heads, a, kv, max_ctx, max_length, vocab, eos;
    uint32_t rate, mels, fft, hop, win, clip, search;
    float enc_eps, dec_eps, enc_theta, dec_theta, ff_scale, preemph;
    const Tensor *mel_fb, *window, *out_norm, *pre_bias, *dec_norm;
    Matrix pre_out, bridge, emb;
    std::array<const Tensor*, 5> sub_w, sub_b;
    std::vector<EncoderLayer> encoder;
    std::vector<DecoderLayer> decoder;
    std::vector<float> folded;
    size_t alignment_head_bytes = 0;
};
}
