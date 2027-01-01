#pragma once
#include "arena.hpp"
#include <chrono>
#include <functional>
#include <fstream>
#include "pipelines.hpp"

namespace flash {
enum class KvMode {f32,f16,b4,b8};
struct CrossCache {
    struct Layer {Buffer k,v;};
    std::vector<Layer> layers;
    uint32_t frames=0,lease=0;
    bool retryable=false;
};
struct DecodeResult {
    std::vector<uint32_t> ids;
    uint32_t decisions;
    double gpu_ms;
};
class Decoder {
public:
    Decoder(const Device& device,const Pipelines& pipes,const Cohere& model,const Weights& weights,
            bool materialize_logits=false,KvMode mode=KvMode::f32,bool disable_fast_decode=false);
    CrossCache allocate_cross(Arena& arena,uint32_t frames) const;
    double prepare(Arena& arena,Buffer encoded,const CrossCache& cache) const;
    DecodeResult run(Arena& arena,const CrossCache& cache,std::span<const uint32_t> prompt,
                     uint32_t k_step,uint32_t max_new_tokens) const;
    std::vector<DecodeResult> run_batch(Arena& arena,std::span<const CrossCache> caches,
        std::span<const uint32_t> prompt,uint32_t k_step,uint32_t max_new_tokens) const;
    using Refill=std::function<size_t(std::span<const uint32_t>)>;
    using Complete=std::function<void(uint32_t,DecodeResult)>;
    using GpuWindow=std::function<void(std::chrono::steady_clock::time_point,std::chrono::steady_clock::time_point)>;
    void run_stream(Arena& arena,std::span<CrossCache> caches,std::span<const uint32_t> prompt,
                    uint32_t k_step,uint32_t max_new_tokens,const Refill& refill,const Complete& complete,
                    std::span<float> prefill_logits={},const GpuWindow& observe_gpu={},
                    std::span<float> first_gen_logits={}) const;
    std::vector<float> diagnostic_logits(Arena& arena,const CrossCache& cache,std::span<const uint32_t> prefix) const;
    std::vector<float> diagnostic_step_logits(Arena& arena,const CrossCache& cache,std::span<const uint32_t> prefix) const;
    double prepare_batch(Arena& scratch,Buffer encoded,std::span<const CrossCache* const> caches,Buffer persistent,
                         bool reuse_encoded=false) const;
    size_t cross_bytes(uint32_t frames) const;
    double prepare_bounded(Arena& arena,Buffer encoded,std::span<const Seq> sequences,std::span<const CrossCache> caches) const;
private:
    bool paged() const {return mode_==KvMode::b4 || mode_==KvMode::b8;}
    CrossCache::Layer cross_layer(const Arena& arena,const CrossCache& cache,size_t layer) const;
    const Device& device_;
    const Pipelines& pipes_;
    const Cohere& m_;
    const Weights& w_;
    bool materialize_logits_;
    KvMode mode_;
    bool disable_fast_decode_;
    mutable std::ofstream decision_trace_;
    mutable uint64_t next_admission_=0;
};
}
