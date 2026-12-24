#include "ane/encoder.hpp"
#include "audio/chunker.hpp"
#include "audio/mel.hpp"
#include "bench/counters.hpp"
#include "metal/decoder.hpp"
#include "metal/encoder.hpp"
#include "model/tokenizer.hpp"
#include "output/writers.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace flash;

namespace {
struct Difference { double rms=0,max=0; };
Difference compare(std::span<const float> a,std::span<const float> b) {
    if (a.size()!=b.size() || a.empty()) throw std::runtime_error("different fixture shapes");
    double squares=0,maximum=0;
    for (size_t i=0;i<a.size();++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite fixture output");
        const auto error=double(a[i])-b[i];
        maximum=std::max(maximum,std::abs(error));
        squares+=error*error;
    }
    return {std::sqrt(squares/a.size()),maximum};
}
size_t winner(std::span<const float> logits) {
    return std::max_element(logits.begin(),logits.end())-logits.begin();
}
}

int main(int argc,char** argv) try {
    @autoreleasepool {
        if (argc==3 && std::string_view(argv[1])=="--plan-only") {
            std::cout<<AneEncoder::compute_plan_json(argv[2])<<'\n';
            return 0;
        }
        if (argc!=4) throw std::runtime_error("usage: ane_encoder_check GGUF MODEL_DIR WAV");
        const Cohere model(argv[1]);
        const Device device;
        const Weights weights(device,model.gguf);
        const Pipelines pipes(device,{},&model,0,true);
        const Encoder encoder(device,pipes,model,weights,true);
        const Decoder decoder(device,pipes,model,weights,true);
        const Tokenizer tokenizer(model.gguf,model.vocab);
        AneEncoder ane(argv[2],sha256_file(argv[1],false).value);
        Arena scratch(device,48'000'000);
        const auto prompt=tokenizer.prompt("zh","verbatim");
        const auto prepare=[&](std::span<const float> rows,uint32_t count) {
            scratch.rewind(0);
            const auto cross=decoder.allocate_cross(scratch,count);
            const auto mark=scratch.mark();
            auto encoded=scratch.floats(rows.size());
            std::memcpy(encoded.contents(),rows.data(),rows.size_bytes());
            decoder.prepare(scratch,encoded,cross);
            scratch.rewind(mark);
            return cross;
        };
        const auto logits=[&](std::span<const float> rows,uint32_t count,std::span<const uint32_t> prefix) {
            return decoder.diagnostic_logits(scratch,prepare(rows,count),prefix);
        };
        auto add_report=[&](std::string_view name,uint32_t frames,std::span<const float> features) {
            const auto prediction=ane.predict(features,frames,true);
            scratch.rewind(0);
            const auto count=Encoder::time_rows(frames);
            auto output=scratch.floats(size_t(count)*model.d);
            const auto mark=scratch.mark();
            auto input=scratch.floats(features.size());
            std::memcpy(input.contents(),features.data(),features.size_bytes());
            const auto metal_ms=encoder.run(scratch,input,output,frames,mark);
            const auto* data=static_cast<const float*>(output.contents());
            const std::vector<float> metal(data,data+size_t(count)*model.d);
            const auto error=compare(metal,prediction.rows);
            const auto base=logits(metal,count,prompt);
            const auto candidate=logits(prediction.rows,count,prompt);
            const auto initial=compare(base,candidate);
            auto prefix=prompt;
            if (name=="speech_first_chunk") {
                auto reference=decoder.run(scratch,prepare(metal,count),prompt,8,29);
                prefix.insert(prefix.end(),reference.ids.begin(),reference.ids.end());
            } else prefix.push_back(uint32_t(winner(base)));
            const auto forced_base=logits(metal,count,prefix);
            const auto forced_candidate=logits(prediction.rows,count,prefix);
            const auto forced=compare(forced_base,forced_candidate);
            std::cout<<"{\"name\":"<<json_string(name)<<",\"frames\":"<<frames<<",\"encoder_rows\":"<<count
                     <<",\"coreml_predict_ms\":"<<prediction.predict_ms<<",\"metal_gpu_ms\":"<<metal_ms
                     <<",\"coreml_convert_ms\":"<<prediction.convert_ms<<",\"padded_absmax\":"<<prediction.padded_max
                     <<",\"encoder_rms_delta\":"<<error.rms<<",\"encoder_max_delta\":"<<error.max
                     <<",\"prompt_logit_rms_delta\":"<<initial.rms<<",\"prompt_logit_max_delta\":"<<initial.max
                     <<",\"prompt_argmax\":["<<winner(base)<<','<<winner(candidate)<<']'
                     <<",\"forced_prefix_length\":"<<prefix.size()
                     <<",\"forced_logit_rms_delta\":"<<forced.rms<<",\"forced_logit_max_delta\":"<<forced.max
                     <<",\"forced_argmax\":["<<winner(forced_base)<<','<<winner(forced_candidate)<<"]}"<<std::endl;
        };
        std::cout<<std::setprecision(10)<<"{\"coreml_load_ms\":"<<ane.load_ms()
                 <<",\"coreml_load_footprint_delta\":"<<ane.load_footprint_delta()<<"}"<<std::endl;
        std::vector<float> edge(model.mels);
        edge.front()=1;
        add_report("edge_1",1,edge);
        std::vector<float> odd(17*model.mels);
        for (size_t i=0;i<odd.size();++i) odd[i]=float(int(i%19)-9)/19.f;
        add_report("odd_17",17,odd);
        std::vector<float> silence(3201*model.mels);
        add_report("silence_3201",3201,silence);
        std::vector<float> impulse(3499*model.mels);
        impulse.front()=1;impulse.back()=-1;
        add_report("boundary_impulse_3499",3499,impulse);
        impulse.resize(3500*model.mels);impulse.at(impulse.size()-1)=1;
        add_report("boundary_impulse_3500",3500,impulse);
        PcmReader audio(argv[3]);
        Chunker chunker(audio,model.rate,model.clip,model.search);
        const auto chunk=chunker.next();
        if (!chunk) throw std::runtime_error("empty WAV fixture");
        const auto frames=uint32_t(chunk->samples.size()/model.hop);
        std::vector<float> features(size_t(frames)*model.mels);
        Mel(model).compute(chunk->samples,features);
        add_report("speech_first_chunk",frames,features);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"Core ML check: "<<e.what()<<'\n';
    return 1;
}
