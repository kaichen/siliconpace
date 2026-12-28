#include "audio/chunker.hpp"
#include "audio/mel.hpp"
#include "cohere_v2.h"
#include "test.hpp"
#include <algorithm>
#include <limits>

namespace pinned {
#include "reference_chunks.inc"
}
using namespace flash;
int main() {
    const auto base=root/"models/cohere-transcribe-2-nano-q8_0.gguf";
    const auto audio=root/"data/zh_2m.wav";
    if (!std::filesystem::exists(base) || !std::filesystem::exists(audio)) return 77;
    Cohere model(base);
    Mel mel(model);
    auto p=cohere_v2_context_default_params();
    p.use_gpu=false;p.verbosity=0;
    std::unique_ptr<cohere_v2_context,decltype(&cohere_v2_free)> ref(
        cohere_v2_init_from_file(base.c_str(),p),cohere_v2_free);
    CHECK(ref);
    float max_abs=0;
    auto compare=[&](std::span<const int16_t> pcm) {
        std::vector<float> samples(pcm.size());
        std::ranges::transform(pcm,samples.begin(),[](int16_t s){return s*0x1p-15f;});
        int t=0;
        std::unique_ptr<float,decltype(&free)> reference(cohere_v2_compute_mel(ref.get(),samples.data(),samples.size(),&t),free);
        std::vector<float> ours(size_t(t)*128);
        CHECK(mel.compute(pcm,ours)==uint32_t(t));
        float diff=0; size_t worst=0;
        for (size_t i=0;i<ours.size();++i) if (std::abs(ours[i]-reference.get()[i])>diff) {
            diff=std::abs(ours[i]-reference.get()[i]);worst=i;
        }
        std::cout<<"samples "<<pcm.size()<<", max "<<diff<<" at frame "<<worst/128<<", band "<<worst%128
                 <<" ("<<ours[worst]<<" vs "<<reference.get()[worst]<<")"<<std::endl;
        max_abs=std::max(max_abs,diff);
    };
    std::vector<int16_t> fixtures(321,0);
    fixtures[0]=std::numeric_limits<int16_t>::min();
    fixtures.back()=std::numeric_limits<int16_t>::max();
    compare(fixtures);
    compare(std::span(fixtures).first(160));
    compare(std::vector<int16_t>(481,42));
    CHECK(chunk_length(std::vector<int16_t>(560000,0),560000,80000)==560000);
    CHECK(chunk_length(std::vector<int16_t>(560001,0),560000,80000)==480000);
    std::vector<int16_t> quiet_last(560001,42);
    std::fill(quiet_last.begin()+558400,quiet_last.end(),0);
    CHECK(chunk_length(quiet_last,560000,80000)==480000);
    PcmReader readback(audio);
    std::vector<int16_t> all(1920000);
    CHECK(readback.read(all)==all.size() && readback.decoder()=="pcm16");
    std::vector<float> as_float(all.size());
    std::ranges::transform(all,as_float.begin(),[](int16_t s){return s*0x1p-15f;});
    const auto spans=pinned::chunks(as_float.data(),as_float.size(),16000,35,5);
    PcmReader source(audio);
    Chunker split(source,16000,35,5);
    for (auto [a,b]:spans) {
        const auto got=split.next();
        CHECK(got && got->span.start==a && got->span.end==b);
        compare(got->samples);
    }
    CHECK(!split.next());
    std::cout<<spans.size()<<" exact spans; max absolute Mel difference "<<max_abs<<'\n';
    CHECK(max_abs<1e-4f);
}
