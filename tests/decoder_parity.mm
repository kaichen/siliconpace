#include "audio/mel.hpp"
#include "audio/chunker.hpp"
#include "audio/pcm.hpp"
#include "metal/decoder.hpp"
#include "metal/encoder.hpp"
#include "model/tokenizer.hpp"
#include "cohere_v2.h"
#include "test.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>
using namespace flash;
namespace {
uint32_t winner(const std::vector<float>& logits) {
    CHECK(std::ranges::all_of(logits,[](float x){return std::isfinite(x);}));
    return uint32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
}
void cross_feed_pages(const Device& device,const Pipelines& pipes,const std::filesystem::path& audio) {
    const auto path=root/"models/cohere-transcribe-2-nano-q4_k.gguf";
    if (!std::filesystem::exists(path)) return;
    const Cohere model(path);
    const Weights weights(device,model.gguf);
    const Tokenizer tokenizer(model.gguf,model.vocab);
    auto prefix=tokenizer.prompt("zh","verbatim");
    auto p=cohere_v2_context_default_params();
    p.use_gpu=true;p.verbosity=0;p.word_timestamps=false;
    std::unique_ptr<cohere_v2_context,decltype(&cohere_v2_free)> crisp(cohere_v2_init_from_file(path.c_str(),p),cohere_v2_free);
    CHECK(crisp);
    PcmReader reader(audio);
    Chunker chunks(reader,model.rate,model.clip,model.search);
    CHECK(chunks.next());
    const auto chunk=chunks.next();
    CHECK(chunk && chunk->span.start==545600 && chunk->span.end==1027200);
    std::vector<float> samples(chunk->samples.size());
    std::ranges::transform(chunk->samples,samples.begin(),[](auto x){return x*0x1p-15f;});
    int frames=0,t=0,width=0;
    std::unique_ptr<float,decltype(&free)> mel(cohere_v2_compute_mel(crisp.get(),samples.data(),samples.size(),&frames),free);
    CHECK(mel);
    std::unique_ptr<float,decltype(&free)> encoded(cohere_v2_run_encoder(crisp.get(),mel.get(),frames,&t,&width,nullptr,0),free);
    CHECK(encoded && width==int(model.d) && t==int(Encoder::time_rows(frames)));
    const std::vector<int32_t> prompt(prefix.begin(),prefix.end());
    int count=0,steps=0;
    std::unique_ptr<int32_t,decltype(&free)> generated(cohere_v2_decode_greedy(crisp.get(),encoded.get(),t,prompt.data(),
        int(prompt.size()),0,&count,nullptr,&steps),free);
    CHECK(generated && count>29);
    prefix.insert(prefix.end(),generated.get(),generated.get()+29);
    CHECK(prefix.size()==35);

    const auto frames_out=uint32_t(t);
    Arena source_arena(device,24'000'000);
    Encoder encoder(device,pipes,model,weights);
    auto native=source_arena.floats(size_t(t)*width);
    const auto frontier=source_arena.mark();
    auto feature=source_arena.floats(size_t(frames)*model.mels);
    std::memcpy(feature.contents(),mel.get(),feature.bytes);
    encoder.run(source_arena,feature,native,frames,frontier);
    for (const auto* source:{encoded.get(),static_cast<float*>(native.contents())}) {
        std::vector<float> reference;
        for (const auto mode:{KvMode::f32,KvMode::b4,KvMode::b8}) {
            const bool bounded=mode!=KvMode::f32;
            Arena arena(device,38'000'000,bounded);
            Decoder decoder(device,pipes,model,weights,true,mode);
            const auto cache=decoder.allocate_cross(arena,frames_out);
            const auto keep=arena.mark();
            auto input=arena.floats(size_t(t)*width);
            std::memcpy(input.contents(),source,input.bytes);
            if (bounded) {
                const Seq seq{0,frames_out};
                decoder.prepare_bounded(arena,input,{&seq,1},{&cache,1});
            } else decoder.prepare(arena,input,cache);
            arena.rewind(keep);
            const auto logits=decoder.diagnostic_logits(arena,cache,prefix);
            const auto best=winner(logits);
            if (!bounded) reference=logits;
            double squared=0,maximum=0;
            for (size_t i=0;i<logits.size();++i) {
                const double delta=double(logits[i])-reference[i];
                squared+=delta*delta;maximum=std::max(maximum,std::abs(delta));
            }
            std::cout<<(source==encoded.get() ? "Crisp" : "Flash")<<" encoder, cache "<<int(mode)<<", 35-position prefix, id "<<best
                     <<", logit RMS delta "<<std::sqrt(squared/logits.size())<<", max delta "<<maximum<<'\n';
            if (mode==KvMode::b4 && source==encoded.get()) CHECK(best==winner(reference));
            if (bounded) {
                CHECK(arena.peak()<arena.capacity());
                arena.release(cache.lease);
            }
        }
    }
    Arena credits(device,4096,true);
    auto a=credits.acquire(900,ArenaUse::self_kv),b=credits.acquire(900,ArenaUse::cross_kv);
    auto c=credits.acquire(900,ArenaUse::self_kv);
    std::memset(credits.lease(c).contents(),0x71,900);
    credits.release(b);
    CHECK(credits.available()==1024 && credits.packed_available()==2048);
    credits.compact_persistent();
    CHECK(*static_cast<uint8_t*>(credits.lease(c).contents())==0x71);
    CHECK(credits.available()==2048);
    bool denied=false;
    try {credits.take(2049);} catch (const std::runtime_error&) {denied=true;}
    CHECK(denied);
    credits.release(a);credits.release(c);
    const auto queued=credits.acquire(2048,ArenaUse::queued_encoder);
    auto slab=credits.lease(queued);
    std::memset(slab.sub(1024,1024).contents(),0x38,1024);
    credits.trim_queue_prefix(queued,1024);
    CHECK(credits.available()==3072);
    CHECK(credits.lease(queued).offset==slab.offset+1024 && credits.lease(queued).bytes==1024);
    credits.compact_persistent();
    CHECK(*static_cast<uint8_t*>(credits.lease(queued).contents())==0x38);
    credits.release(queued);
}
}
int main(int argc,char** argv) {
    @autoreleasepool {
        CHECK(argc==2);
        const auto file=root/"models/cohere-transcribe-2-nano-q8_0.gguf";
        const auto audio=root/"data/zh_2m.wav";
        if (!std::filesystem::exists(file) || !std::filesystem::exists(audio)) return 77;
        const auto cache=std::filesystem::path(argv[1]);
        Cohere model(file);
        const Tokenizer tokenizer(model.gguf,model.vocab);
        const auto ids=tokenizer.prompt("zh","verbatim");
        const auto device=Device();
        const auto pipes=Pipelines(device,cache);
        const auto w=Weights(device,model.gguf);
        Mel mel(model);
        Encoder encoder(device,pipes,model,w);
        Decoder decoder(device,pipes,model,w);
        auto p=cohere_v2_context_default_params();
        p.use_gpu=true;p.verbosity=0;p.word_timestamps=false;
        std::unique_ptr<cohere_v2_context,decltype(&cohere_v2_free)> ref(
            cohere_v2_init_from_file(file.c_str(),p),cohere_v2_free);
        CHECK(ref);
        PcmReader pcm(audio);
        std::vector<int16_t> samples(64000);
        CHECK(pcm.read(samples)==samples.size());
        std::vector<float> floats(samples.size());
        std::ranges::transform(samples,floats.begin(),[](auto s){return s*0x1p-15f;});
        std::unique_ptr<cohere_v2_result,decltype(&cohere_v2_result_free)> result(
            cohere_v2_transcribe_ex(ref.get(),floats.data(),floats.size(),"zh","verbatim"),cohere_v2_result_free);
        CHECK(result);
        auto frames=uint32_t(samples.size()/model.hop),rows=Encoder::time_rows(frames);
        Arena arena(device,48'000'000);
        const auto cross=decoder.allocate_cross(arena,rows);
        const std::vector<int16_t> silence(16000);
        const uint32_t silence_frames=uint32_t(silence.size()/model.hop);
        const auto short_cross=decoder.allocate_cross(arena,Encoder::time_rows(silence_frames));
        const auto keep=arena.mark();
        auto x=arena.floats(size_t(rows)*model.d);
        const auto mark=arena.mark();
        auto m=arena.floats(size_t(frames)*model.mels);
        mel.compute(samples,{static_cast<float*>(m.contents()),size_t(frames)*model.mels});
        encoder.run(arena,m,x,frames,mark);
        int reference_m=0, reference_t=0, reference_d=0;
        std::unique_ptr<float,decltype(&free)> reference_mel(
            cohere_v2_compute_mel(ref.get(),floats.data(),floats.size(),&reference_m),free);
        std::unique_ptr<float,decltype(&free)> reference_encoder(
            cohere_v2_run_encoder(ref.get(),reference_mel.get(),reference_m,&reference_t,&reference_d,nullptr,0),free);
        CHECK(reference_encoder && reference_t==int(rows) && reference_d==int(model.d));
        const auto* actual=static_cast<const float*>(x.contents());
        double delta_sq=0, reference_sq=0, maximum=0;
        for (size_t i=0;i<size_t(rows)*model.d;++i) {
            const double delta=actual[i]-reference_encoder.get()[i], expected=reference_encoder.get()[i];
            CHECK(std::isfinite(delta));
            delta_sq+=delta*delta;reference_sq+=expected*expected;
            maximum=std::max(maximum,std::abs(delta));
        }
        const auto nrmse=std::sqrt(delta_sq/reference_sq);
        std::cout<<"encoder final output max error "<<maximum<<", normalized RMS error "<<nrmse<<'\n';
        CHECK(nrmse<0.02);
        decoder.prepare(arena,x,cross);
        std::vector<uint32_t> reference(result->tokens,result->tokens+result->n_tokens);
        CHECK(!reference.empty());
        for (const uint32_t k:{1,4,8,16}) {
            arena.rewind(keep);
            auto decoded=decoder.run(arena,cross,ids,k,0);
            CHECK(decoded.ids==reference);
        }
        arena.rewind(keep);
        const CrossCache copies[]{cross,cross};
        auto packed=decoder.run_batch(arena,copies,ids,8,0);
        CHECK(packed[0].ids==reference && packed[1].ids==reference);
        // Silence and speech reach EOS at different positions.
        arena.rewind(keep);
        auto silence_encoded=arena.floats(size_t(short_cross.frames)*model.d);
        const auto silence_mark=arena.mark();
        auto silence_mel=arena.floats(size_t(silence_frames)*model.mels);
        mel.compute(silence,{static_cast<float*>(silence_mel.contents()),size_t(silence_frames)*model.mels});
        encoder.run(arena,silence_mel,silence_encoded,silence_frames,silence_mark);
        decoder.prepare(arena,silence_encoded,short_cross);
        arena.rewind(keep);
        const auto short_result=decoder.run(arena,short_cross,ids,1,0);
        CHECK(short_result.decisions!=reference.size()+1);
        const CrossCache input[]{cross,short_cross,short_cross,cross,short_cross};
        const std::vector<uint32_t> expected[]{reference,short_result.ids,short_result.ids,reference,short_result.ids};
        for (const uint32_t k:{1,4,8,16}) {
            arena.rewind(keep);
            CrossCache slots[]{cross,cross};
            size_t submitted=0,completed=0;
            size_t job[2]{};
            bool live[2]{};
            decoder.run_stream(arena,slots,ids,k,0,[&](std::span<const uint32_t> free) {
                size_t admitted=0;
                for (const auto slot:free) {
                    if (submitted==std::size(input)) break;
                    CHECK(!live[slot]);
                    slots[slot]=input[submitted];
                    job[slot]=submitted++;
                    live[slot]=true;
                    ++admitted;
                }
                return admitted;
            },[&](uint32_t slot,DecodeResult result) {
                CHECK(live[slot] && result.ids==expected[job[slot]]);
                live[slot]=false;
                ++completed;
            });
            CHECK(completed==std::size(input));
        }
        std::cout<<reference.size()<<" exact greedy IDs and heterogeneous rolling slots at K=1,4,8,16\n";
        cross_feed_pages(device,pipes,audio);
    }
}
