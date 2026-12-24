#include "cohere.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace flash {
Cohere::Cohere(const std::filesystem::path& path) : gguf(path) {
    if (gguf.string("general.architecture") != "cohere-transcribe-v2")
        throw std::runtime_error("expected GGUF architecture cohere-transcribe-v2");
    auto n = [&](const char* key) {
        const auto v = gguf.u32(std::string("cohere_transcribe_v2.") + key);
        if (!v || v > 65536) throw std::runtime_error(std::string("invalid model dimension: ") + key);
        return v;
    };
    auto real = [&](const char* key) {
        const auto v = gguf.f32(std::string("cohere_transcribe_v2.") + key);
        if (!std::isfinite(v) || v <= 0) throw std::runtime_error(std::string("invalid model scalar: ") + key);
        return v;
    };
    const uint32_t layers = n("encoder.n_layers"), dec_layers = n("decoder.n_layers");
    d = n("encoder.d_model"); f = n("encoder.ffn_dim"); h = n("encoder.n_heads");
    head = d / h; conv_kernel = n("encoder.conv_kernel"); channels = n("encoder.subsampling_channels");
    e = n("decoder.d_model"); u = n("decoder.ffn_dim"); q_heads = n("decoder.n_heads");
    kv_heads = n("decoder.n_kv_heads"); a = n("decoder.head_dim"); kv = kv_heads * a;
    max_ctx = n("decoder.max_ctx"); max_length = n("decoder.max_length"); vocab = n("vocab_size");
    eos = gguf.u32("tokenizer.ggml.eos_token_id");
    rate = n("audio.sample_rate"); mels = n("audio.n_mels"); fft = n("audio.n_fft");
    hop = n("audio.hop_length"); win = n("audio.win_length");
    clip = n("audio.max_clip_s"); search = n("audio.overlap_chunk_s");
    enc_eps = real("encoder.rms_norm_eps"); dec_eps = real("decoder.rms_norm_eps");
    enc_theta = real("encoder.rope_theta"); dec_theta = real("decoder.rope_theta");
    ff_scale = real("encoder.ff_residual_scale"); preemph = real("audio.preemphasis");
    if (d % h || head % 2 || head > 160 || d > 1280 || h > 8 || !a || a > 160 || a % 2 ||
        e / a != q_heads || e % a || e > 1024 || q_heads % kv_heads || eos >= vocab ||
        layers > 48 || dec_layers > 8 || f > 3840 || u > 3072 || conv_kernel % 2 != 1 ||
        conv_kernel > 9 || channels != 256 || rate != 16000 || mels != 128 || fft != 512 ||
        win != 400 || hop != 160 || clip > 35 || search > clip ||
        max_length > 512 || vocab > 16384)
        throw std::runtime_error("unsupported Cohere dimensions");
    const std::string prefix = "cohere_transcribe_v2.encoder.";
    if ((gguf.has(prefix+"head_dim") && gguf.u32(prefix+"head_dim") != head) ||
        (gguf.has(prefix+"subsampling_factor") && gguf.u32(prefix+"subsampling_factor") != 8) ||
        (gguf.has(prefix+"qk_norm") && !gguf.boolean(prefix+"qk_norm")))
        throw std::runtime_error("incompatible encoder metadata");

    auto tensor = [&](const std::string& name, std::initializer_list<uint64_t> shape, bool fp32 = true) {
        const auto& t = gguf.tensor(name);
        if (!std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()) ||
            (fp32 && t.type != WeightType::f32))
            throw std::runtime_error("invalid shape or type for " + name);
        return &t;
    };
    auto vec = [&](const std::string& name, uint32_t size) { return tensor(name, {size}); };
    auto mat = [&](const std::string& name, uint32_t in, uint32_t out) {
        return Matrix{tensor(name, {in,out}, false), 0, out};
    };
    auto qkv = [&](const std::string& base, const std::string& sep, uint32_t width, uint32_t key_width) {
        if (gguf.find(base + "qkv.weight")) {
            const auto m = mat(base + "qkv.weight", width, width + 2*key_width);
            return std::array{Matrix{m.tensor,0,width}, Matrix{m.tensor,width,key_width},
                              Matrix{m.tensor,width+key_width,key_width}};
        }
        return std::array{mat(base + sep + "q.weight",width,width),
                          mat(base + sep + "k.weight",width,key_width),
                          mat(base + sep + "v.weight",width,key_width)};
    };
    auto ff = [&](const std::string& scope, const std::string& base, uint32_t width, uint32_t wide, bool enc) {
        FeedForward result{};
        result.norm = vec(scope + (enc ? "norm.weight" : "ffn_norm.weight"), width);
        if (gguf.find(base + "gate_up.weight")) {
            auto m = mat(base + "gate_up.weight", width, 2*wide);
            result.gate = {m.tensor,0,wide}; result.up = {m.tensor,wide,wide};
            if (enc && gguf.find(base + "gate_up.bias")) {
                result.gate_bias = result.up_bias = vec(base + "gate_up.bias", 2*wide);
                result.up_bias_first = wide;
            }
        } else {
            result.gate = mat(base + "gate.weight",width,wide);
            result.up = mat(base + "up.weight",width,wide);
            if (enc) {
                result.gate_bias = vec(base + "gate.bias",wide);
                result.up_bias = vec(base + "up.bias",wide);
            }
        }
        result.down = mat(base + "down.weight",wide,width);
        if (enc) result.down_bias = vec(base + "down.bias",width);
        return result;
    };
    mel_fb = tensor("fe.mel_fb", {fft/2+1, mels});
    window = vec("fe.window",win);
    const std::array indices{0,2,3,5,6};
    for (size_t i = 0; i < indices.size(); ++i) {
        const std::string base = "enc.pre.conv." + std::to_string(indices[i]);
        sub_w[i] = (i == 2 || i == 4) ? tensor(base+".weight",{1,1,channels,channels})
                                       : tensor(base+".weight",{3,3,1,channels});
        sub_b[i] = vec(base+".bias",channels);
    }
    pre_out = mat("enc.pre.out.weight",16*channels,d);
    pre_bias = vec("enc.pre.out.bias",d);
    out_norm = vec("enc.out_norm.weight",d);
    bridge = mat("enc.bridge.weight",d,e);
    emb = mat("dec.emb.weight",e,vocab);
    dec_norm = vec("dec.out_norm.weight",e);
    const size_t fold_width = size_t(d) * (conv_kernel+1);
    folded.resize(fold_width * layers);
    for (uint32_t i = 0; i < layers; ++i) {
        const std::string b = "enc.blk." + std::to_string(i) + ".";
        EncoderLayer l{};
        l.ff1 = ff(b+"ff1.",b+"ff1.",d,f,true);
        l.ff2 = ff(b+"ff2.",b+"ff2.",d,f,true);
        l.attn_norm = vec(b+"attn.norm.weight",d);
        auto pr = qkv(b+"attn.", "", d,d);
        l.q=pr[0]; l.k=pr[1]; l.v=pr[2];
        l.q_norm=vec(b+"attn.q_norm.weight",head); l.k_norm=vec(b+"attn.k_norm.weight",head);
        l.out=mat(b+"attn.out.weight",d,d); l.attn_bias=vec(b+"attn.out.bias",d);
        l.conv_norm=vec(b+"conv.norm.weight",d);
        l.pw1=mat(b+"conv.pw1.weight",d,2*d); l.pw1_bias=vec(b+"conv.pw1.bias",2*d);
        l.pw2=mat(b+"conv.pw2.weight",d,d); l.pw2_bias=vec(b+"conv.pw2.bias",d);
        auto weights = gguf.floats(*tensor(b+"conv.dw.weight",{conv_kernel,1,d}));
        auto bias = gguf.floats(*vec(b+"conv.dw.bias",d));
        auto gamma = gguf.floats(*vec(b+"conv.bn.weight",d));
        auto beta = gguf.floats(*vec(b+"conv.bn.bias",d));
        auto mean = gguf.floats(*vec(b+"conv.bn.mean",d));
        auto var = gguf.floats(*vec(b+"conv.bn.var",d));
        float* bank = folded.data() + i*fold_width;
        for (uint32_t ch = 0; ch < d; ++ch) {
            if (!(var[ch] >= 0)) throw std::runtime_error("invalid BatchNorm variance in " + b);
            const float scale = gamma[ch]/std::sqrt(var[ch]+1e-5f);
            for (uint32_t j = 0; j < conv_kernel; ++j)
                bank[j*d+ch] = weights[ch*conv_kernel+j]*scale;
            bank[d*conv_kernel+ch] = (bias[ch]-mean[ch])*scale+beta[ch];
        }
        encoder.push_back(l);
    }
    for (uint32_t i = 0; i < dec_layers; ++i) {
        const std::string b = "dec.blk." + std::to_string(i) + ".";
        DecoderLayer l{};
        l.self_norm=vec(b+"attn_norm.weight",e); l.cross_norm=vec(b+"cross_norm.weight",e);
        auto pr=qkv(b+"attn_","",e,kv);
        l.q=pr[0]; l.k=pr[1]; l.v=pr[2]; l.out=mat(b+"attn_o.weight",e,e);
        l.q_norm=vec(b+"attn_q_norm.weight",a); l.k_norm=vec(b+"attn_k_norm.weight",a);
        l.cq=mat(b+"cross_q.weight",e,e); l.ck=mat(b+"cross_k.weight",e,e);
        l.cv=mat(b+"cross_v.weight",e,e); l.co=mat(b+"cross_o.weight",e,e);
        l.cq_norm=vec(b+"cross_q_norm.weight",a); l.ck_norm=vec(b+"cross_k_norm.weight",a);
        l.ff=ff(b,b+"ffn_",e,u,false);
        decoder.push_back(l);
    }
    for (auto& [name,t] : gguf.tensors())
        if (name.starts_with("ctc.") || name.starts_with("wb.")) alignment_head_bytes += t.bytes;
}
}
