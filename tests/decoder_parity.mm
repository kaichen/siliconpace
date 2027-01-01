#include "audio/mel.hpp"
#include "audio/chunker.hpp"
#include "audio/pcm.hpp"
#include "bench/counters.hpp"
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
struct Top2 { uint32_t id1=0,id2=0; float v1=-INFINITY,v2=-INFINITY; };
Top2 top2(const std::vector<float>& logits) {
    CHECK(logits.size()>=2 && std::ranges::all_of(logits,[](float x){return std::isfinite(x);}));
    Top2 t;
    for (uint32_t i=0;i<uint32_t(logits.size());++i) {
        const float v=logits[i];
        if (v>t.v1) { t.v2=t.v1;t.id2=t.id1;t.v1=v;t.id1=i; }
        else if (v>t.v2) { t.v2=v;t.id2=i; }
    }
    return t;
}
void compare_fast_logits(const char* label,const std::vector<float>& ref,const std::vector<float>& fast,float max_tol) {
    CHECK(ref.size()==fast.size());
    const auto rt=top2(ref),ft=top2(fast);
    double sq=0,max_abs=0;
    for (size_t i=0;i<ref.size();++i) {
        const double d=double(fast[i])-double(ref[i]);
        sq+=d*d;
        max_abs=std::max(max_abs,std::abs(d));
    }
    const double rms=std::sqrt(sq/ref.size());
    std::cout<<label
             <<" | ref top1=("<<rt.id1<<','<<rt.v1<<") top2=("<<rt.id2<<','<<rt.v2<<") margin="<<(rt.v1-rt.v2)
             <<" | fast top1=("<<ft.id1<<','<<ft.v1<<") top2=("<<ft.id2<<','<<ft.v2<<") margin="<<(ft.v1-ft.v2)
             <<" | rms_delta="<<rms<<" max_abs_delta="<<max_abs<<'\n';
    if (rt.id1!=ft.id1)
        std::cout<<"  FIRST DIVERGENCE in "<<label<<": ref="<<rt.id1<<" fast="<<ft.id1
                 <<" ref_margin="<<(rt.v1-rt.v2)<<" max_abs_delta="<<max_abs<<'\n';
    CHECK(max_abs<=max_tol);
}
void fast_decode_logits_parity(const Device& device,const std::filesystem::path& cache,
                               const std::filesystem::path& audio,bool q4=false) {
    const auto full_path=root/(q4 ? "models/cohere-transcribe-2-q4_0.gguf" : "models/cohere-transcribe-2-q8_0.gguf");
    if (!std::filesystem::exists(full_path)) return;
    const Cohere model(full_path);
    const Weights weights(device,model.gguf);
    const Tokenizer tokenizer(model.gguf,model.vocab);
    const auto prefix=tokenizer.prompt("zh","verbatim");
    Pipelines pipes(device,cache,&model,0,true,true);
    PcmReader pcm(audio);
    std::vector<int16_t> samples(64000);
    CHECK(pcm.read(samples)==samples.size());
    const auto frames=uint32_t(samples.size()/model.hop),rows=Encoder::time_rows(frames);
    Arena arena(device,64'000'000);
    Encoder encoder(device,pipes,model,weights,true);
    Decoder ref_dec(device,pipes,model,weights,true,KvMode::f32,true);
    Decoder fast_dec(device,pipes,model,weights,true,KvMode::f32,false);
    const auto cross=ref_dec.allocate_cross(arena,rows);
    const auto keep=arena.mark();
    auto x=arena.floats(size_t(rows)*model.d);
    const auto mark=arena.mark();
    auto m=arena.floats(size_t(frames)*model.mels);
    Mel mel(model);
    mel.compute(samples,{static_cast<float*>(m.contents()),size_t(frames)*model.mels});
    encoder.run(arena,m,x,frames,mark);
    ref_dec.prepare(arena,x,cross);
    arena.rewind(keep);
    if (q4) {
        Pipelines production(device,cache,&model,0,false,true);
        Decoder generation(device,production,model,weights);
        const auto expected=ref_dec.run(arena,cross,prefix,1,12);
        for (uint32_t n:{1,2,3,4}) {
            arena.rewind(keep);
            Counters counts(true);
            const auto results=generation.run_batch(arena,std::vector<CrossCache>(n,cross),prefix,4,12);
            CHECK(results.size()==n);
            for (const auto& item:results)
                CHECK(item.ids==expected.ids && item.decisions==expected.decisions);
            const auto json=counts.json();
            for (auto family:{"low_qkv_q4_0","low_gate_q4_0","low_cross_q4_0","low_dense_q4_0","low_head_q4_0"})
                CHECK(json.find(family)!=std::string::npos);
            CHECK(json.find(n==1 ? "decode_cross_128" : "decode_cross_fused")!=std::string::npos);
        }
        return;
    }
    std::string ref_json,fast_json;
    std::vector<float> ref_step,fast_step;
    {
        Counters counters(true);
        ref_step=ref_dec.diagnostic_step_logits(arena,cross,prefix);
        ref_json=counters.json();
    }
    arena.rewind(keep);
    {
        Counters counters(true);
        fast_step=fast_dec.diagnostic_step_logits(arena,cross,prefix);
        fast_json=counters.json();
    }
    CHECK(ref_json.find("\"decode_self_pair\"")==std::string::npos);
    CHECK(ref_json.find("\"decode_cross_fused\"")==std::string::npos);
    CHECK(fast_json.find("\"decode_self_pair\"")!=std::string::npos);
    CHECK(fast_json.find("\"decode_cross_fused\"")!=std::string::npos);
    CHECK(fast_json.find("low_qkv_")==std::string::npos);
    compare_fast_logits("Full Q8_0 gen-step (fast paired_self+fused_cross vs ref)",ref_step,fast_step,0.05f);

    // Use the real throughput pipelines with a single physical slot and FP32 KV.
    Pipelines production(device,cache,&model,0,false,true);
    Decoder generation(device,production,model,weights);
    arena.rewind(keep);
    auto expected=ref_dec.run(arena,cross,prefix,1,12);
    arena.rewind(keep);
    Counters counts(true);
    auto actual=generation.run(arena,cross,prefix,8,12);
    CHECK(actual.ids==expected.ids && actual.decisions==expected.decisions);
    CHECK(counts.json().find("low_qkv_q8_0")!=std::string::npos);
}
void quant_routes(const Device& device,const std::filesystem::path& cache,const std::filesystem::path& audio,
                  std::string_view file) {
    const auto path=root/"models"/file;
    if (!std::filesystem::exists(path)) return;
    Cohere model(path);
    const bool mixed=model.emb.tensor->type==WeightType::q6_k;
    const Weights weights(device,model.gguf);
    const auto prefix=Tokenizer(model.gguf,model.vocab).prompt("zh","verbatim");
    const Pipelines pipes(device,cache,&model,0,false,true);
    const Decoder generation(device,pipes,model,weights);
    const Decoder control(device,pipes,model,weights,false,KvMode::f32,true);
    PcmReader pcm(audio);
    std::vector<int16_t> samples(64000);
    CHECK(pcm.read(samples)==samples.size());
    const auto frames=uint32_t(samples.size()/model.hop),rows=Encoder::time_rows(frames);
    Arena arena(device,96'000'000);
    const auto cross=generation.allocate_cross(arena,rows);
    const auto keep=arena.mark();
    auto x=arena.floats(size_t(rows)*model.d);
    const auto mark=arena.mark();
    auto mel=arena.floats(size_t(frames)*model.mels);
    Mel(model).compute(samples,{static_cast<float*>(mel.contents()),size_t(frames)*model.mels});
    {
        Counters counts(true);
        Encoder(device,pipes,model,weights,true).run(arena,mel,x,frames,mark);
        if (model.head==96) CHECK(counts.json().find("enc_attn_mma_packed_96")!=std::string::npos);
    }
    generation.prepare(arena,x,cross);
    arena.rewind(keep);
    const auto expected=control.run(arena,cross,prefix,1,8);
    CHECK(expected.ids.size()==8);
    const auto type=model.decoder.front().q.tensor->type;
    for (uint32_t n:{1,2,3,4,5,9,16}) {
        arena.rewind(keep);
        Counters counts(true);
        const auto results=generation.run_batch(arena,std::vector<CrossCache>(n,cross),prefix,4,8);
        CHECK(results.size()==n);
        for (const auto& item:results) CHECK(item.ids==expected.ids && item.decisions==expected.decisions);
        const auto json=counts.json();
        auto used=[&](std::string_view name){return json.find(name)!=std::string::npos;};
        CHECK(used(projection_name("low_qkv_",type))==(n<=4));
        CHECK(used(projection_name("low_gate_",type))==(n<=4));
        CHECK(used(projection_name("low_cross_",type))==(n<=4));
        CHECK(used(projection_name("low_dense_",model.decoder.front().out.tensor->type))==(n<=4));
        CHECK(used("low_head_")==(!mixed && n<=4));
        if (mixed && n==1) CHECK(used("decode_gemv_q5_k") && used("head_tile_max_q6_k"));
        if (n>4) {
            const bool direct=n<=8 && type==WeightType::q4_0 && pipes.direct_lane_ok() && direct_dec8_enabled();
            const auto kernel=direct ? "dec_mma8_direct_" : n<=8 ? "dec_mma8_" : "dec_mma_";
            CHECK(used(projection_name(kernel,type))==(model.d==1280));
            CHECK(used(projection_name("dec_gate2_",type))==(model.d==1280));
            if (model.d==768) CHECK(used("decode_cross_128"));
            CHECK(used("decode_self_pair"));
        }
    }
    if (mixed) {
        // Reuse valid mapped weights with deliberately heterogeneous projection groups.
        auto& layer=model.decoder.front();
        layer.k.tensor=layer.out.tensor;
        auto up=*layer.ff.down.tensor;
        std::swap(up.shape[0],up.shape[1]);
        layer.ff.up.tensor=&up;
        arena.rewind(keep);
        const auto ref=control.run(arena,cross,prefix,1,4);
        arena.rewind(keep);
        Counters counts(true);
        const auto result=generation.run(arena,cross,prefix,1,4);
        CHECK(result.ids==ref.ids && result.decisions==ref.decisions);
        CHECK(counts.json().find("gate_up_swiglu")!=std::string::npos);
        CHECK(counts.json().find("low_gate_q4_k")!=std::string::npos);
    }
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
            Decoder decoder(device,pipes,model,weights,true,mode,true);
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
                Decoder ref_dec(device,pipes,model,weights,true,mode,true);
                Decoder fast_dec(device,pipes,model,weights,true,mode,false);
                const auto ref_pre=ref_dec.diagnostic_logits(arena,cache,prefix);
                const auto fast_pre=fast_dec.diagnostic_logits(arena,cache,prefix);
                const std::string tag=(source==encoded.get() ? "Crisp " : "Flash ")+std::string(mode==KvMode::b4 ? "b4" : "b8");
                compare_fast_logits((tag+" prefill").c_str(),ref_pre,fast_pre,0.05f);
                CHECK(top2(ref_pre).id1==top2(fast_pre).id1);
                const auto ref_step=ref_dec.diagnostic_step_logits(arena,cache,prefix);
                const auto fast_step=fast_dec.diagnostic_step_logits(arena,cache,prefix);
                compare_fast_logits((tag+" gen-step").c_str(),ref_step,fast_step,0.05f);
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
        {
            const Pipelines production(device,cache,&model,0,false,true);
            CHECK(production.nano_throughput() && !pipes.nano_throughput() && reference.size()>=8);
            const Decoder generation(device,production,model,w);
            {
                arena.rewind(keep);
                auto encoded=arena.floats(size_t(rows)*model.d);
                const auto scratch=arena.mark();
                auto features=arena.floats(size_t(frames)*model.mels);
                mel.compute(samples,{static_cast<float*>(features.contents()),size_t(frames)*model.mels});
                Counters counts(true);
                Encoder(device,production,model,w,true).run(arena,features,encoded,frames,scratch);
                CHECK(counts.json().find("enc_attn_mma_packed_96")!=std::string::npos);
                double error=0;
                for (size_t i=0;i<size_t(rows)*model.d;++i) {
                    const double delta=static_cast<const float*>(encoded.contents())[i]-reference_encoder.get()[i];
                    error+=delta*delta;
                }
                CHECK(std::sqrt(error/reference_sq)<0.02);
            }
            for (uint32_t n:{1,2,3,4,5,8,9,16,17,32}) {
                arena.rewind(keep);
                const std::vector<CrossCache> slots(n,cross);
                Counters counts(true);
                const auto results=generation.run_batch(arena,slots,ids,4,8);
                CHECK(results.size()==n);
                for (const auto& item:results) {
                    CHECK(item.ids.size()==8 && item.decisions==8);
                    CHECK(std::equal(item.ids.begin(),item.ids.end(),reference.begin(),reference.begin()+8));
                }
                const auto json=counts.json();
                CHECK((json.find("low_gate_q8_0")!=std::string::npos)==(n<=4));
                CHECK((json.find("dec_gate2_q8_0")!=std::string::npos)==(n>4));
                CHECK((json.find("decode_down8_q8_0")!=std::string::npos)==(n>4 && n<=24));
                CHECK((json.find("scale_swiglu_rows")!=std::string::npos)==(n>24));
                CHECK((json.find("dec_mma8")!=std::string::npos)==(n>4 && n<=8));
                CHECK((json.find("dec_mma_q8_0")!=std::string::npos)==(n>8));
                CHECK(json.find("decode_cross_128")!=std::string::npos);
                CHECK(json.find("decode_self_pair")!=std::string::npos);
            }
            const Pipelines diagnostic(device,cache,&model,0,true,true);
            CHECK(!diagnostic.nano_throughput() && !diagnostic.low_decode());
            const Pipelines compact(device,cache,&model,0,false,false);
            CHECK(!compact.nano_throughput() && !compact.low_decode());
        }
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
        for (auto name:{"cohere-transcribe-2-nano-q3_k_s.gguf","cohere-transcribe-2-nano-q4_k.gguf",
                       "cohere-transcribe-2-q4_k.gguf","cohere-transcribe-2-q4_0.gguf","cohere-transcribe-2-q3_k_s.gguf",
                       "cohere-transcribe-2.0-nano-Q4_K_M.gguf","cohere-transcribe-2.0-Q4_K_M.gguf"})
            quant_routes(device,cache,audio,name);
        cross_feed_pages(device,pipes,audio);
        fast_decode_logits_parity(device,cache,audio);
        fast_decode_logits_parity(device,cache,audio,true);
    }
}
