#include "model.hpp"
#include "metal.hpp"
#include "noise.hpp"
#include "prompt.hpp"
#include "wave.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <numeric>
#include <utility>

namespace ming {
namespace {
constexpr u32 context = 512;
constexpr u32 maxBatch = 4;
constexpr u32 latent = 64;
constexpr u32 textDim = 896;
constexpr u32 flowDim = 1024;
constexpr u32 ffDim = 4864;
constexpr u32 spectrum = 3530;
constexpr u32 kvStride = 256; // two heads, each with 64 keys and 64 values
constexpr u32 textLayers = 24;
constexpr u32 flowLayers = 8;

struct Position { u32 base, pos; };
struct Mix { u32 left, right; float weight; };

struct Scratch {
    u32 capacity = 0;
    Buffer x, norm, q, k, v, attention, delta, a, positions;

    void reserve(Metal &gpu, u32 rows) {
        if (gpu.commands)
            throw std::logic_error("Cannot grow Scratch while Metal command buffer is active");
        if (rows <= capacity) return;
        u32 size = (rows + 31) / 32 * 32;
        for (Buffer *p : {&x, &norm, &q, &k, &v, &attention, &delta})
            *p = gpu.make(size * flowDim);
        a = gpu.make(size * ffDim);
        positions = gpu.make(size * sizeof(Position) / sizeof(BF));
        capacity = size;
    }
};

struct QwenLayer {
    Buffer before, after;
    Linear q, k, v, out, gate, up, down;
    QwenLayer(const Weights &w, const std::string &p)
        : before(w.vector(p+"input_layernorm.weight", textDim)),
          after(w.vector(p+"post_attention_layernorm.weight", textDim)),
          q(w.linear(p+"self_attn.q_proj", textDim, textDim)),
          k(w.linear(p+"self_attn.k_proj", textDim, 128)),
          v(w.linear(p+"self_attn.v_proj", textDim, 128)),
          out(w.linear(p+"self_attn.o_proj", textDim, textDim, false)),
          gate(w.linear(p+"mlp.gate_proj", textDim, ffDim, false)),
          up(w.linear(p+"mlp.up_proj", textDim, ffDim, false)),
          down(w.linear(p+"mlp.down_proj", ffDim, textDim, false)) {}
};

struct Qwen {
    std::vector<QwenLayer> layers;
    Buffer final;
    Qwen(const Weights &w, const std::string &p) : final(w.vector(p+"norm.weight", textDim)) {
        for (u32 i = 0; i < textLayers; ++i)
            layers.emplace_back(w, p+"layers."+std::to_string(i)+".");
    }
};

struct FlowLayer {
    Buffer before, after;
    Linear q, k, v, out, up, down;
    FlowLayer(const Weights &w, const std::string &p)
        : before(w.vector(p+"norm1.weight", flowDim)), after(w.vector(p+"norm2.weight", flowDim)),
          q(w.linear(p+"attn.to_q", flowDim, flowDim)),
          k(w.linear(p+"attn.to_k", flowDim, flowDim)),
          v(w.linear(p+"attn.to_v", flowDim, flowDim)),
          out(w.linear(p+"attn.to_out.0", flowDim, flowDim)),
          up(w.linear(p+"mlp.ff.0.0", flowDim, 4096)),
          down(w.linear(p+"mlp.ff.2", 4096, flowDim)) {}
};

struct Flow {
    std::vector<FlowLayer> layers;
    Linear embed, project;
    Buffer norm;
    Flow(const Weights &w, const std::string &p, u32 out)
        : embed(w.linear(p+"x_embedder", latent, flowDim)),
          project(w.linear(p+"final_layer.linear", flowDim, out)),
          norm(w.vector(p+"final_layer.norm_final.weight", flowDim)) {
        for (u32 i = 0; i < flowLayers; ++i)
            layers.emplace_back(w, p+"blocks."+std::to_string(i)+".");
    }
};

// Time warping is part of the Ming sampling schedule. Preserve the BF16
// rounding points before building the 256-component sinusoidal features.
std::vector<float> timesteps(int n) {
    std::vector<int> ticks;
    switch (n) {
        case 5:  ticks = {0,2,4,8,16,32}; break;
        case 6:  ticks = {0,2,4,6,8,16,32}; break;
        case 7:  ticks = {0,2,4,6,8,16,24,32}; break;
        case 10: ticks = {0,2,4,6,8,12,16,20,24,28,32}; break;
        case 12: ticks = {0,2,4,6,8,10,12,14,16,20,24,28,32}; break;
        case 16: ticks = {0,1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32}; break;
    }
    std::vector<float> times(n+1);
    for (int i = 0; i <= n; ++i) {
        float t = f32(bf(ticks.empty() ? float(i) / n : float(ticks[i]) / 32));
        float phase = f32(bf(f32(bf(std::numbers::pi_v<float> / 2)) * t));
        float cosine = f32(bf(std::cos(phase)));
        times[i] = f32(bf(t - f32(bf(f32(bf(cosine - 1)) + t))));
    }
    return times;
}

Buffer phases(Metal &gpu, u32 count, float base) {
    auto buffer = gpu.make(count * 32 * 4);
    auto *p = buffer.data<float>();
    for (u32 i = 0; i < count; ++i) {
        for (u32 j = 0; j < 32; ++j) {
            float theta = i * std::exp(-float(j) * std::log(base) / 32);
            *p++ = std::cos(theta);
            *p++ = std::sin(theta);
        }
    }
    return buffer;
}

struct Row {
    std::vector<int> ids;
    Noise noise;
    std::vector<BF> patches;
    bool complete = false;
    u32 length() const { return u32(patches.size()) / latent; }
};

// Streaming repeats the current VAE prefix at geometrically growing intervals.
// Hold back one patch for interpolation and overlap-add, blend at the boundary.
struct Stream {
    const Emit &emit;
    u32 next = 4;
    size_t index = 0, sent = 0;
    Wave previous;
    void publish(Wave &wave, bool final) {
        size_t hold = final ? 0 : 3528;
        if (wave.size() <= hold + sent) {
            if (final) throw std::runtime_error("Ming revised audio already sent");
            return;
        }
        size_t end = wave.size() - hold;
        if (sent) {
            std::copy_n(previous.begin(), sent, wave.begin());
            size_t n = std::min<size_t>(220, end - sent);
            for (size_t i = 0; i < n; ++i) {
                float t = float(i) / std::max<size_t>(1, n - 1);
                wave[sent+i] = previous[sent+i] * (1 - t) + wave[sent+i] * t;
            }
        } else if (!final && std::none_of(wave.begin(), wave.begin() + end,
                                         [](float x){ return std::abs(x) * 32767 > 0.5f; })) {
            return;
        }
        emit(wave.data() + sent, end - sent);
        if (final) {
            ++index;
            sent = 0;
            previous.clear();
        } else {
            sent = end;
            previous = std::move(wave);
        }
    }
};
} // namespace

// Bind the complete network against a validated tensor index. The CLI check
// builds this table without a GPU so installers can reject a wrong checkpoint
// before replacing a serving process.
struct Network {
    Weights w;
    Network(id<MTLDevice> device, const std::string &file, const std::string &precision)
        : w(device, file, precision) {}
    Qwen text{w, "model.model."}, audio{w, "audio.decoder.decoder."};
    Flow dit{w, "flowloss.cfm.model.", latent}, agg{w, "linear_proj_audio.", textDim};
    Linear tokens = w.linear("model.model.embed_tokens", textDim, 151936, false);
    Linear stop = w.linear("stop_head", textDim, 2);
    Linear first = w.linear("audio.decoder.fc1", latent, textDim);
    Linear head = w.linear("audio.decoder.head.out", textDim, spectrum);
    Linear cond = w.linear("flowloss.cfm.model.c_embedder.cond_embedder", textDim, flowDim);
    Linear timeIn = w.linear("flowloss.cfm.model.t_embedder.time_mlp.0", 256, flowDim);
    Linear timeOut = w.linear("flowloss.cfm.model.t_embedder.time_mlp.2", flowDim, flowDim);
    Buffer window = w.vector("audio.decoder.head.istft.window", 3528);
    Buffer cls = w.linear("linear_proj_audio.word_embedder", flowDim, 1, false).weight;
};

struct Model::Impl : Network {
    Metal gpu;
    Tokenizer tokenizer;
    Buffer textPhase = phases(gpu, context * 4, 1e6f), flowPhase = phases(gpu, 3, 1e4f);
    Buffer kv = gpu.make(textLayers * maxBatch * context * kvStride);
    Buffer hidden = gpu.make(maxBatch * textDim), logits = gpu.make(maxBatch * 2);
    Buffer history = gpu.make(maxBatch * latent), y = gpu.make(maxBatch * latent);
    Buffer conditioning = gpu.make(maxBatch * flowDim), past = gpu.make(maxBatch * flowDim);
    Buffer now = gpu.make(maxBatch * flowDim), prediction = gpu.make(maxBatch * 2 * latent);
    Buffer times;
    std::vector<float> deltas;
    Scratch s;
    size_t peak = 0;

    Impl(const std::string &path, const std::string &precision, const std::string &file, Metal metal = {})
        : Network(metal.device, file, precision), gpu(std::move(metal)), tokenizer(path) {
        prepareTime(10);
    }

    void finish() {
        gpu.finish();
        peak = std::max<size_t>(peak, gpu.device.currentAllocatedSize);
    }

    void prepareTime(int steps) {
        if (gpu.commands)
            throw std::logic_error("Cannot call prepareTime while Metal command buffer is active");
        if (steps < 1 || steps > 1024) throw std::runtime_error("Ming steps must be in 1..1024");
        if (int(deltas.size()) == steps) return;
        auto t = timesteps(steps);
        auto features = gpu.make(steps * 256), projected = gpu.make(steps * flowDim);
        auto *dst = features.data();
        for (int i = 0; i < steps; ++i) {
            float scaled = f32(bf(t[i] * 1000));
            for (int j = 0; j < 128; ++j) {
                float phase = scaled * std::exp(-float(j) * std::log(10000.0f) / 127);
                dst[i*256+j] = bf(std::sin(phase));
                dst[i*256+j+128] = bf(std::cos(phase));
            }
        }
        times = gpu.make(steps * flowDim);
        gpu.begin();
        gpu.linear(timeIn, features, projected, steps);
        gpu.run(gpu.silu, steps * flowDim, {projected});
        gpu.linear(timeOut, projected, times, steps);
        finish();
        deltas.resize(steps);
        for (int i = 0; i < steps; ++i) deltas[i] = f32(bf(t[i+1] - t[i]));
    }

    // The text backbone writes persistent per-layer KV. The AudioVAE has no
    // recurrent state and can reuse one layer's temporary KV across all 24.
    void qwen(const Qwen &net, u32 rows, const Buffer &cache, const Buffer &output, bool vae) {
        const u32 windowSize = vae ? 64 : context;
        // Fold the previous block's residual into the next normalization.
        for (u32 i = 0; i < textLayers; ++i) {
            auto &l = net.layers[i];
            auto layer = vae ? cache : cache.at(i * maxBatch * context * kvStride);
            gpu.rms(s.x, l.before, s.norm, rows, textDim, i ? s.delta : Buffer{});
            gpu.linear(l.q, s.norm, s.q, rows);
            gpu.linear(l.k, s.norm, s.k, rows);
            gpu.linear(l.v, s.norm, s.v, rows);
            gpu.run(gpu.rope, rows * 512, {s.q, s.k, s.v, layer, s.positions, textPhase});
            if (!vae && rows <= maxBatch) {
                gpu.activate(gpu.decode, {s.q, layer, s.positions, s.attention});
                gpu.launch(rows * 14 * 256, 256);
            } else {
                gpu.activate(gpu.causal, {s.q, layer, s.positions, s.attention});
                gpu.arg(4, windowSize);
                gpu.launch(rows * textDim / 2);
            }
            gpu.linear(l.out, s.attention, s.delta, rows);
            gpu.rms(s.x, l.after, s.norm, rows, textDim, s.delta);
            gpu.linear(l.gate, s.norm, s.a, rows);
            gpu.linear(l.up, s.norm, s.a, rows, Activation::swiglu);
            gpu.linear(l.down, s.a, s.delta, rows);
        }
        gpu.rms(s.x, net.final, output, rows, textDim, s.delta);
    }

    void project(const Flow &net, u32 batch, u32 length, u32 target, const Buffer &out) {
        u32 rows = batch * length;
        for (u32 i = 0; i < flowLayers; ++i) {
            const auto &l = net.layers[i];
            gpu.rms(s.x, l.before, s.norm, rows, flowDim, i ? s.delta : Buffer{});
            gpu.acousticQKV(l.q, l.k, l.v, s.norm, s.q, s.k, s.v, rows);
            if (i + 1 < flowLayers) {
                gpu.activate(gpu.acoustic, {s.q, s.k, s.v, flowPhase, s.attention});
                gpu.arg(5, length);
                gpu.launch(rows * flowDim / 2);
                gpu.linear(l.out, s.attention, s.delta, rows);
                gpu.rms(s.x, l.after, s.norm, rows, flowDim, s.delta);
                gpu.linear(l.up, s.norm, s.a, rows, Activation::gelu);
                gpu.linear(l.down, s.a, s.delta, rows);
            } else {
                gpu.activate(gpu.acousticSelect, {s.q, s.k, s.v, flowPhase, s.attention});
                gpu.arg(5, length);
                gpu.arg(6, target);
                gpu.launch(batch * flowDim / 2);
                gpu.linear(l.out, s.attention, s.delta, batch, Activation::none, rows);
                gpu.rms(s.x, l.after, s.norm, batch, flowDim, s.delta, length, target, true);
                gpu.linear(l.up, s.norm, s.a, batch, Activation::gelu, rows);
                gpu.linear(l.down, s.a, s.delta, batch, Activation::none, rows);
            }
        }
        gpu.rms(s.x, net.norm, s.norm, batch, flowDim, s.delta, length, target, true);
        gpu.linear(net.project, s.norm, out, batch);
    }

    void diffuse(u32 batch) {
        gpu.linear(cond, hidden, conditioning, batch);
        gpu.linear(dit.embed, history, past, batch);
        for (size_t i = 0; i < deltas.size(); ++i) {
            gpu.linear(dit.embed, y, now, batch);
            gpu.activate(gpu.condition, {times.at(i * flowDim), conditioning, cond.bias, past, now, s.x});
            gpu.arg(6, batch);
            gpu.launch(batch * 6 * flowDim);
            project(dit, batch * 2, 3, 2, prediction);
            gpu.activate(gpu.euler, {y, prediction});
            gpu.arg(2, deltas[i]);
            gpu.launch(batch * latent);
        }
    }

    void prefill(const std::vector<Row> &rows) {
        u32 count = 0;
        for (auto &row : rows) count += row.ids.size();
        s.reserve(gpu, std::max<u32>(count, maxBatch * 6));
        u32 at = 0;
        for (u32 i = 0; i < rows.size(); ++i) {
            const auto &ids = rows[i].ids;
            bool replaced = false;
            for (u32 j = 0; j < ids.size(); ++j, ++at) {
                auto *dst = s.x.data() + at * textDim;
                if (!replaced && j && ids[j-1] == 151652 && ids[j] == 151654) {
                    std::fill_n(dst, textDim, BF(0));
                    replaced = true;
                } else tokens.embed(ids[j], dst);
                s.positions.data<Position>()[at] = {i * context, j};
            }
        }
        gpu.begin();
        qwen(text, count, kv, s.norm, false);
        finish();
        at = 0;
        for (u32 i = 0; i < rows.size(); ++i) {
            at += rows[i].ids.size();
            std::copy_n(s.norm.data() + (at-1) * textDim, textDim, hidden.data() + i * textDim);
        }
    }

    // The batch is one packed, unpadded stream. Base offsets isolate both
    // attention and interpolation. The last frame never reads another sentence.
    std::vector<Wave> decode(const std::vector<const Row *> &rows) {
        if (rows.empty()) return {};
        u32 patches = 0;
        for (const auto *row : rows) patches += row->length();
        u32 frames = patches * 4;
        s.reserve(gpu, frames);
        auto mix = gpu.make(frames * sizeof(Mix) / sizeof(BF));
        auto cache = gpu.make(frames * kvStride);
        u32 start = 0;
        for (const auto *row : rows) {
            std::copy(row->patches.begin(), row->patches.end(), s.a.data() + start * latent);
            for (u32 i = 0; i < row->length()*4; ++i) {
                float x = (i + 0.5f) * 0.25f - 0.5f;
                int left = int(std::floor(x));
                u32 frame = start * 4 + i;
                mix.data<Mix>()[frame] = {start + u32(std::max(left, 0)),
                    start + std::min(u32(left+1), row->length()-1), x - left};
                s.positions.data<Position>()[frame] = {start * 4, i};
            }
            start += row->length();
        }
        gpu.begin();
        gpu.linear(first, s.a, s.norm, patches);
        gpu.run(gpu.upsample, frames * textDim, {s.norm, mix, s.x});
        qwen(audio, frames, cache, s.norm, true);
        gpu.linear(head, s.norm, s.a, frames);
        finish();
        std::vector<Wave> result;
        start = 0;
        for (auto *row : rows) {
            auto *src = s.a.data() + start * spectrum;
            result.emplace_back(reconstruct(src, row->length()*4, window.data()));
            start += row->length()*4;
        }
        return result;
    }

    std::vector<Wave> generate(const std::vector<std::string> &fragments, const Request &req,
                               const std::function<void()> &checkpoint, const Emit &emit) {
        if (fragments.empty() || fragments.size() > maxBatch) throw std::runtime_error("Expected 1..4 fragments");
        prepareTime(req.steps);
        Stream stream{emit, 4, 0, 0, {}};
        std::vector<Row> rows;
        std::vector<u32> active;
        std::vector<Wave> result(fragments.size());
        for (u32 i = 0; i < fragments.size(); ++i) {
            auto ids = tokenizer.prompt(fragments[i], req.voice, req.instruct, req.language);
            if (ids.empty() || ids.size() >= context) throw std::runtime_error("Ming prompt exhausts the 512-position cache");
            rows.push_back({std::move(ids), Noise(req.seed + i), {}, false});
            active.push_back(i);
        }
        prefill(rows);
        for (u32 step = 0; !active.empty(); ++step) {
            @autoreleasepool {
                u32 batch = u32(active.size());
                for (u32 j = 0; j < batch; ++j) {
                    auto slot = active[j];
                    auto &row = rows[slot];
                    row.noise.next(y.data() + j * latent);
                    BF *pastRow = history.data() + j * latent;
                    if (step) std::copy_n(row.patches.end() - latent, latent, pastRow);
                    else std::fill_n(pastRow, latent, BF(0));
                    s.positions.data<Position>()[j] = {slot * context, u32(row.ids.size()) + step - 1};
                }
                gpu.begin();
                if (step) {
                    gpu.linear(agg.embed, history, now, batch);
                    gpu.run(gpu.cls, batch * 2 * flowDim, {cls, now, s.x});
                    project(agg, batch, 2, 0, s.x);
                    qwen(text, batch, kv, hidden, false);
                }
                if (step >= 4) gpu.linear(stop, hidden, logits, batch);
                diffuse(batch);
                finish();
                u32 keep = 0;
                for (u32 j = 0; j < batch; ++j) {
                    u32 slot = active[j];
                    auto &row = rows[slot];
                    auto *patch = y.data() + j * latent;
                    row.patches.insert(row.patches.end(), patch, patch + latent);
                    auto *stopLogits = logits.data() + j * 2;
                    row.complete = step >= 4 && f32(stopLogits[1]) > f32(stopLogits[0]);
                    if (!row.complete && row.ids.size() + row.length() < context) active[keep++] = slot;
                }
                active.resize(keep);
                if (checkpoint) checkpoint();
                if (emit && !active.empty() && step+1 >= stream.next) {
                    stream.next *= 2;
                    while (stream.index < rows.size()) {
                        auto &row = rows[stream.index];
                        if (!row.complete && row.length() + row.ids.size() >= context) break;
                        auto &wave = result[stream.index];
                        wave = std::move(decode({&row}).front());
                        stream.publish(wave, row.complete);
                        if (!row.complete) break;
                    }
                }
            }
        }
        std::vector<const Row *> final;
        for (size_t i = stream.index; i < rows.size(); ++i)
            if (rows[i].complete) final.push_back(&rows[i]);
        auto waves = decode(final);
        size_t cursor = 0;
        for (size_t i = stream.index; i < rows.size(); ++i) {
            if (rows[i].complete) {
                result[i] = std::move(waves[cursor++]);
            } else {
                if (stream.sent) throw std::runtime_error("Cannot retry a sentence after streaming its prefix");
                auto [left, right] = bisect(fragments[i]);
                Request retry = req;
                retry.seed += i;
                auto halves = generate({left, right}, retry, checkpoint, {});
                result[i] = std::move(halves[0]);
                result[i].insert(result[i].end(), halves[1].begin(), halves[1].end());
            }
            if (emit) stream.publish(result[i], true);
        }
        return result;
    }
};

Model::Model(const std::string &path, const std::string &precision, const std::string &file)
    : impl_(std::make_unique<Impl>(path, precision, file)) {}
void Model::check(const std::string &path, const std::string &precision, const std::string &file) {
    Tokenizer tokenizer(path);
    Network network(nil, file, precision);
}
Model::~Model() = default;
std::string Model::device() const { return impl_->gpu.device.name.UTF8String; }
size_t Model::peakBytes() const { return impl_->peak; }
double Model::gpuSeconds() const { return impl_->gpu.seconds; }
std::vector<Wave> Model::generate(const std::vector<std::string> &fragments, const Request &req,
                                  const std::function<void()> &checkpoint, const Emit &emit) {
    return impl_->generate(fragments, req, checkpoint, emit);
}
} // namespace ming
