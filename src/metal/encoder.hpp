#pragma once
#include "arena.hpp"
#include "pipelines.hpp"

namespace flash {
class Encoder {
public:
    Encoder(const Device& device,const Pipelines& pipes,const Cohere& model,const Weights& weights,bool throughput=false);
    double run(Arena& arena,Buffer mel,Buffer output,uint32_t frames,size_t mel_mark) const;
    struct Input {Buffer mel;uint32_t frames;};
    double run_batch(Arena& arena,std::span<const Input> inputs,Buffer output,size_t mel_mark,
                     std::string_view diagnostic="encoder_pack") const;
    double subsample_one(Arena& arena,Input input,Buffer output) const;
    double run_bounded(Arena& arena,std::span<const Seq> sequences,Buffer output,std::string_view diagnostic,
                       size_t layers_per_command=0) const;
    static uint32_t time_rows(uint32_t frames) {return (frames+7)/8;}
private:
    void subsample(Commands& cmd,Arena& arena,Buffer mel,Buffer output,uint32_t frames) const;
    const Device& device_;
    const Pipelines& pipes_;
    const Cohere& m_;
    const Weights& w_;
    Buffer folded_,sincos_;
    bool throughput_;
};
}
