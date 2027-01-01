#include "app_paths.hpp"
#include "engine.hpp"
#include "ane/encoder.hpp"
#include "ane/package.hpp"
#include "ane/replay.hpp"
#include "ane/scheduler.hpp"
#include "audio/mel.hpp"
#include "bench/counters.hpp"
#include "metal/encoder.hpp"
#include "metal/decoder.hpp"
#include "output/writers.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <map>
#include <deque>
#include <cstdio>
#include <future>
#include <cstring>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace flash {
namespace {
std::vector<ReplayEntry> read_ane_replay(const char* path) {
    if (!path || !*path) return {};
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read Core ML routing replay");
    std::vector<ReplayEntry> routes;
    auto is_int=[&](id v) {
        if (![v isKindOfClass:NSNumber.class] ||
            CFGetTypeID((__bridge CFTypeRef)v)==CFBooleanGetTypeID()) return false;
        const double d=[v doubleValue];
        return std::isfinite(d) && std::trunc(d)==d;
    };
    for (std::string line;std::getline(input,line);) @autoreleasepool {
        NSData* bytes=[NSData dataWithBytes:line.data() length:line.size()];
        id json=[NSJSONSerialization JSONObjectWithData:bytes options:0 error:nullptr];
        if (![json isKindOfClass:NSDictionary.class]) throw std::runtime_error("invalid Core ML routing replay record");
        NSDictionary* row=json;
        NSNumber* index=row[@"chunk_index"];
        NSString* backend=row[@"backend"];
        if (!is_int(index) || ![index isEqual:@(routes.size())] ||
            ![backend isKindOfClass:NSString.class]) throw std::runtime_error("invalid Core ML routing replay order");
        ReplayEntry entry{};
        if ([backend isEqualToString:@"ane"]) entry.route=EncoderJob::Route::ane;
        else if ([backend isEqualToString:@"metal"]) entry.route=EncoderJob::Route::metal;
        else throw std::runtime_error("invalid Core ML routing replay backend");
        if (id s=row[@"start_sample"];s && s!=NSNull.null) {
            if (!is_int(s) || [s longLongValue]<0) throw std::runtime_error("invalid Core ML replay start_sample");
            entry.start_sample=[s longLongValue];
        }
        if (id e=row[@"end_sample"];e && e!=NSNull.null) {
            if (!is_int(e) || [e longLongValue]<0) throw std::runtime_error("invalid Core ML replay end_sample");
            entry.end_sample=[e longLongValue];
        }
        if (id vr=row[@"valid_rows"];vr && vr!=NSNull.null) {
            if (!is_int(vr) || [vr longLongValue]<0 || [vr unsignedLongLongValue]>UINT32_MAX)
                throw std::runtime_error("invalid Core ML replay valid_rows");
            entry.valid_rows=static_cast<uint32_t>([vr unsignedLongLongValue]);
        }
        if (id ch=row[@"chunker"];ch && ch!=NSNull.null) {
            if (![ch isKindOfClass:NSString.class]) throw std::runtime_error("invalid Core ML replay chunker");
            entry.chunker=std::string([ch UTF8String]);
        }
        if (id sha=row[@"pcm_sha256"];sha && sha!=NSNull.null) {
            if (![sha isKindOfClass:NSString.class]) throw std::runtime_error("invalid Core ML replay pcm_sha256");
            entry.pcm_sha256=std::string([sha UTF8String]);
        }
        routes.push_back(std::move(entry));
    }
    if (routes.empty() || !input.eof()) throw std::runtime_error("empty or unreadable Core ML routing replay");
    return routes;
}

// Keep the GGUF mapping alive longer than all borrowed tensor views. A worker
// is pinned to one configuration. Each job owns its KV, arenas and telemetry.
struct MetalAssets {
    Device device;
    Pipelines pipelines;
    Weights weights;
    MetalAssets(const RunConfig& c,const Cohere& model,Device ready={})
        : device(std::move(ready)),
          pipelines(device,c.shader_cache,&model,c.nano_arena,c.materialize_logits,c.profile=="throughput"),
          weights(device,model.gguf) {}
};

struct Session {
    SessionMeter meter;
    Cohere model;
    Tokenizer tokenizer;
    FileDigest model_hash,engine_hash;
    double hash_ms,exe_hash_ms;
    std::optional<MetalAssets> metal;
    std::unique_ptr<AneEncoder> ane;
    explicit Session(const RunConfig& c) : model(c.model),tokenizer(model.gguf,model.vocab) {
        auto tick=Clock::now();
        model_hash=sha256_file(c.model,c.verify_hash);
        hash_ms=milliseconds(tick);
        tick=Clock::now();
        engine_hash=executable_sha256(c.verify_hash);
        exe_hash_ms=milliseconds(tick);
    }
};

void run_transcription(const RunConfig& c,Session* resident) {
    @autoreleasepool {
        const auto start=Clock::now();
        // Device discovery is independent of GGUF validation and audio I/O.
        // The future joins on early exits. Workers already own a device.
        std::future<Device> opening;
        if (!resident) opening=std::async(std::launch::async,[] {
            @autoreleasepool {return Device{};}
        });
        Writers out(c.output,c.source,c.segments,c.bench);
        Memory memory;
        std::vector<std::pair<std::string_view,uint64_t>> footprint_peak_stages;
        const auto sample_memory=[&](std::string_view stage) {
            const auto prior=memory.peak_footprint;
            memory.sample();
            if (c.bench && memory.peak_footprint>prior) footprint_peak_stages.emplace_back(stage,memory.peak_footprint);
        };
        if (c.bench) sample_memory("entry");
        std::optional<Session> single;
        Session& session=resident ? *resident : single.emplace(c);
        auto& model=session.model;
        const bool requested_adaptive=c.ane==AneMode::adaptive;
        const bool bounded=c.nano_arena!=0;
        const bool compact=c.profile=="compact";
        const auto type=model.encoder.front().ff1.gate.tensor->type;
        if (requested_adaptive && (c.profile!="throughput" || model.d!=AneEncoder::width || model.encoder.size()!=48 ||
                         (type!=WeightType::q8_0 && type!=WeightType::q4_0 && type!=WeightType::q3_k)))
            throw std::runtime_error("--ane-adaptive requires Full Q8_0, Q4_0 or Q3_K and --profile throughput");
        if (c.ane!=AneMode::off && (bounded || model.d!=AneEncoder::width || model.encoder.size()!=48))
            throw std::runtime_error("the ANE bucket is defined for the Full 48-layer encoder");
        const auto& tokenizer=session.tokenizer;
        const auto prompt=tokenizer.prompt(c.language,c.mode);
        PcmReader pcm(c.input,c.pcm_only);
        Chunker chunks(pcm,model.rate,model.clip,model.search,
                       c.chunker=="s2" ? ChunkerMode::s2 : ChunkerMode::legacy);
        Digest pcm_digest,token_digest;
        std::string pcm_sha256;
        const auto& model_hash=session.model_hash;
        const auto hash_ms=resident ? 0. : session.hash_ms;
        const auto* replay_path=app_env("ANE_REPLAY_ROUTE");
        const bool full=model.d==1280 && model.head==160;
        const uint32_t dec_batch=c.dec_batch.value_or(compact ? 16 :
            full && (type==WeightType::q8_0 || type==WeightType::q3_k) ? 24 :
            type==WeightType::q8_0 || type==WeightType::q4_0 ? 28 : 16);
        const uint32_t requested_limit=bounded ? c.nano_arena : compact ? 1u : std::min(dec_batch,requested_adaptive ? 64u : 32u);
        const uint32_t requested_enc=std::min({c.enc_batch,requested_limit,bounded ? 4u : 16u});

        // Chunker returns a view into a reusable ring. Own only the prefetched prefix.
        // A long PCM WAV cannot fit in one decoder wave even without silence cuts.
        struct Pending {ChunkSpan span;std::vector<int16_t> pcm;};
        std::deque<Pending> prefix_chunks;
        if (!compact && !pcm.has_more_than(uint64_t(requested_limit)*model.clip*model.rate)) {
            while (prefix_chunks.size()<requested_limit && !chunks.exhausted()) {
                auto chunk=chunks.next();
                if (!chunk) break;
                prefix_chunks.push_back({chunk->span,{chunk->samples.begin(),chunk->samples.end()}});
            }
        }
        const bool all_prefetched=chunks.exhausted();
        const uint32_t batch_limit=all_prefetched ? uint32_t(prefix_chunks.size()) : requested_limit;
        const uint32_t enc_limit=std::min(requested_enc,batch_limit);
        const bool skip_ane=requested_adaptive && all_prefetched && batch_limit<=enc_limit && !(replay_path && *replay_path);
        const bool adaptive=requested_adaptive && !skip_ane;
        const bool mixed=c.ane!=AneMode::off && !skip_ane;
        std::vector<int16_t> current_pcm;
        auto next_chunk=[&]() -> std::optional<Chunker::Chunk> {
            if (prefix_chunks.empty()) return all_prefetched ? std::nullopt : chunks.next();
            const auto span=prefix_chunks.front().span;
            current_pcm=std::move(prefix_chunks.front().pcm);
            prefix_chunks.pop_front();
            return Chunker::Chunk{span,current_pcm};
        };
        auto own_samples=[&](std::span<const int16_t> samples) {
            if (samples.data()==current_pcm.data()) return std::move(current_pcm);
            return std::vector<int16_t>(samples.begin(),samples.end());
        };
        const auto package=mixed ? resolve_ane_package(c,model_hash.value,type,replay_path && *replay_path) : AnePackage{};
        // Overlap Core ML loading with Metal setup once the model digest is available.
        const bool reused_ane=mixed && package.ready() && session.ane!=nullptr;
        ScheduleWindow coreml_load_window{};
        auto load_ane=[&] {
            coreml_load_window.first=Clock::now();
            auto ane=std::make_unique<AneEncoder>(package.directory,model_hash.value,c.ane_inflight);
            coreml_load_window.second=Clock::now();
            return ane;
        };
        std::future<std::unique_ptr<AneEncoder>> loading;
        if (adaptive && package.ready() && !replay_path && !reused_ane)
            loading=std::async(std::launch::async,load_ane);
        const auto& engine_hash=session.engine_hash;
        const auto exe_hash_ms=resident ? 0. : session.exe_hash_ms;
        if (c.bench) sample_memory("before_pipelines");
        const auto shader_start=Clock::now();
        const auto pace_mode=c.pace=="eco" ? SP_PACE_ECO : c.pace=="max" ? SP_PACE_MAX : SP_PACE_BALANCED;
        AnePacing pacing(pace_mode,adaptive,reused_ane);
        if (!resident) session.metal.emplace(c,model,opening.get());
        const auto& device=session.metal->device;
        const auto pipes=session.metal->pipelines.for_request(pacing);
        if (c.bench) sample_memory("pipelines");
        const auto shader_ms=milliseconds(shader_start);
        const auto& weights=session.metal->weights;
        Counters counters(c.bench,c.bench_families);
        if (c.bench) counters.residency("model_open",weights.resident_bytes());
        if (bounded && (!compact || model.d!=768 || model.head!=96 || model.e!=1024 || model.kv!=512 || model.decoder.size()!=4))
            throw std::runtime_error("--nano-arena requires a Cohere Nano model and --profile compact");
        const size_t encoder_overlap_credit=model.encoder.front().ff1.gate.tensor->type==WeightType::q4_k ?
            25'000'000 : 22'000'000;
        // A one-slot short request must retain the requested cross-cache precision.
        const auto kv_mode=bounded ? (c.nano_arena==4 ? KvMode::b4 : KvMode::b8) :
            !compact && !c.materialize_logits && !c.bench_families && model.a==128 ? KvMode::f16 : KvMode::f32;
        Decoder decoder(device,pipes,model,weights,c.materialize_logits,kv_mode,c.materialize_logits);
        const auto cross_frames=adaptive ? AneEncoder::row_bucket : Encoder::time_rows(model.clip*model.rate/model.hop);
        const auto cross_max=decoder.cross_bytes(cross_frames);
        const auto self_max=size_t(model.decoder.size())*std::min(model.max_ctx,model.max_length)*model.kv*4;
        // Adaptive admission uploads directly into free decoder slots. Only
        // the Metal lookahead path keeps a separate encoder pack of cross KV.
        // Rounding a nonempty refill up to an encoder pack adds at most enc_limit-1 slots.
        const auto cross_slots=adaptive || all_prefetched ? batch_limit : batch_limit+enc_limit-1;
        // Size for simultaneous prefill of every slot, including diagnostic
        // logits. The extra MB covers slot tables, token IDs and alignment.
        const size_t prefill_bytes=prompt.size()*(3*model.e+2*model.kv+2*model.u)*sizeof(float);
        const size_t head_bytes=c.materialize_logits ? model.vocab*sizeof(float) : ((model.vocab+31)/32)*sizeof(HeadItem);
        const size_t work_bytes=adaptive ? std::max<size_t>(20'000'000,
            batch_limit*(prefill_bytes+head_bytes)+1'000'000) : 20'000'000;
        const size_t capacity=bounded ? 38'000'000 : compact ? std::max<size_t>(24'000'000,cross_max+self_max+1'250'000) :
            std::max<size_t>(48'000'000,cross_max*cross_slots+self_max*batch_limit+work_bytes);
        Arena arena(device,capacity,bounded);
        Encoder encoder(device,pipes,model,weights,!compact);
        const size_t folded=model.folded.size()*sizeof(float);
        if (!resident) std::vector<float>().swap(model.folded);
        Mel mel(model);
        std::string ane_failure;
        bool coreml_loaded=false;
        double coreml_load_ms=0,coreml_load_overlap_ms=0;
        uint64_t coreml_load_footprint=0;
        sample_memory("startup");
        const auto startup=milliseconds(start);
        double mel_ms=0,mel_wait_ms=0,enc_ms=0,cross_ms=0,dec_ms=0,export_ms=0,enc_gpu=0,cross_gpu=0,dec_gpu=0;
        size_t index=0,decisions=0,emissions=0,retry_splits=0,retry_decisions=0;
        int64_t samples=0;
        uint32_t min_m=UINT32_MAX,max_m=0,min_t=UINT32_MAX,max_t=0;
        size_t gpu_peak=device.gpu.currentAllocatedSize;
        const auto model_name=model.gguf.has("general.name") ?
            model.gguf.string("general.name") : std::string_view("Cohere Transcribe 2");
        size_t fused_qkv=0,fused_ffn=0,groups=0;
        for (const auto& layer:model.encoder) {
            fused_qkv+=layer.q.tensor==layer.k.tensor;
            fused_ffn+=(layer.ff1.gate.tensor==layer.ff1.up.tensor)+(layer.ff2.gate.tensor==layer.ff2.up.tensor);
            groups+=2;
        }
        for (const auto& layer:model.decoder) {
            fused_qkv+=layer.q.tensor==layer.k.tensor;
            fused_ffn+=layer.ff.gate.tensor==layer.ff.up.tensor;
            ++groups;
        }
        const size_t qkv_groups=model.encoder.size()+model.decoder.size();
        std::cerr<<"PaceTranscribe "<<model_name<<", "<<device.name()<<", profile "<<c.profile
                 <<", fused QKV "<<fused_qkv<<'/'<<qkv_groups<<", fused FFN "<<fused_ffn<<'/'<<groups
                 <<", greedy Metal, FP32 accumulators, "<<(bounded ? kv_mode==KvMode::b4 ? "B4 Q8/F16 KV" : "B8 Q4/Q8 KV" :
                    kv_mode==KvMode::f16 ? "F16/F16 KV" : "F32/F16 KV")<<'\n';
        uint32_t largest_batch=0, largest_enc_batch=0;
        std::array<size_t,17> encoder_packs{};
        size_t queued_rows_peak=0;
        size_t encoder_scratch_peak=0,encoder_scratch_reserved=0;
        size_t ane_jobs=0,metal_jobs=0,ane_valid_rows=0,metal_valid_rows=0,starvation_events=0;
        size_t ane_fallbacks=0;
        size_t ane_peak_inflight=0;
        uint64_t ane_footprint_peak=0;
        double ane_predict_ms=0,ane_convert_ms=0,ane_first_predict_ms=0,starvation_ms=0,gpu_overlap_ms=0;
        double ane_service_ms=0,ane_busy_ms=0;
        std::string ane_route_json;
        std::vector<std::pair<double,EncoderRates::Plan>> forecasts;
        std::optional<AneProfileStore> profile_store;
        std::optional<AneProfile> learned;
        double encoder_copy_ms=0;
        size_t host_queue_budget=0;
        if (!mixed) pacing.start_meter(session.meter,resident!=nullptr);
        if (mixed) {
            const bool concurrent=c.ane==AneMode::concurrent || adaptive;
            const auto max_frames=AneEncoder::row_bucket;
            const size_t encoder_bytes=size_t(enc_limit)*22'000'000+16'000'000;
            const bool reuse_upload=model.d>=model.e;
            const size_t cross_width=model.d+(reuse_upload ? 2 : 3)*model.e;
            const size_t cross_scratch_bytes=size_t(batch_limit)*max_frames*cross_width*sizeof(float)+256'000;
            Arena scratch(device,std::max(encoder_bytes,cross_scratch_bytes));
            std::vector<CrossCache> pool(batch_limit),storage;
            for (uint32_t i=0;i<batch_limit;++i) storage.push_back(decoder.allocate_cross(arena,max_frames));
            std::vector<EncoderQueue::Job> slot_jobs(batch_limit);
            std::map<size_t,std::pair<ChunkSpan,DecodeResult>> ordered;
            const auto quota=std::max<size_t>(3*batch_limit,EncoderQueue::window);
            host_queue_budget=quota*(size_t(AneEncoder::mel_bucket)*model.mels+size_t(max_frames)*model.d)*sizeof(float);
            const auto replay=read_ane_replay(replay_path);
            if (adaptive && package.ready() && replay.empty()) {
                pacing.configure_traffic(model);
                // A missing package must still take the normal Metal fallback.
                const auto manifest=package.directory/"encoder-m3500.json";
                NSData* data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifest.c_str()]];
                if (data.length) {
                    Digest key;
                    const auto settings=model_hash.value+"|"+std::to_string(c.ane_inflight)+"|"+
                        std::to_string(requested_enc)+"|"+std::to_string(requested_limit)+"|"+std::to_string(c.k_step)+"|"+
                        std::to_string(c.max_new_tokens)+"|"+std::to_string(c.materialize_logits)+"|"+
                        std::to_string(c.bench_families)+"|"+c.pace+"|"+c.chunker;
                    key.append(settings.data(),settings.size());
                    constexpr std::string_view version="pace-v2";
                    key.append(version.data(),version.size());
                    const auto shader=Pipelines::revision();
                    key.append(shader.data(),shader.size());
                    key.append(prompt.data(),prompt.size()*sizeof(uint32_t));
                    key.append(data.bytes,data.length);
                    profile_store.emplace(key.finish());
                    pacing.seed(profile_store->load());
                }
            }
            const auto* trace_path=app_env("ANE_ROUTE_LOG");
            const bool trace=c.bench || (trace_path && *trace_path);
            EncoderQueue jobs(quota,true,c.ane_inflight,
                              {.metal_ms=type==WeightType::q3_k ? 360.0 : 305.0},!replay.empty(),adaptive ? &pacing : nullptr);
            size_t submitted=0,active=0;
            std::vector<ScheduleWindow> ane_windows,gpu_windows;
            std::mutex ane_stats;
            auto first_prediction=Clock::time_point::max();
            std::map<size_t,std::string> routing_trace;
            const auto stream_start=Clock::now();
            auto last_decode=stream_start;
            const auto since_start=[&](auto when) {
                return std::chrono::duration<double,std::milli>(when-stream_start).count();
            };
            std::jthread producer([&](std::stop_token stop) {
                @autoreleasepool {
                    try {
                        // Metal chooses its first pack from one full window. Limit CPU
                        // lookahead to that window (always covered by the queue quota).
                        std::deque<std::future<std::pair<EncoderQueue::Job,double>>> preparing;
                        auto publish=[&](size_t keep) {
                            while (preparing.size()>keep) {
                                auto [job,ms]=preparing.front().get();
                                preparing.pop_front();
                                mel_ms+=ms;
                                jobs.enqueue(std::move(job));
                            }
                        };
                        while (jobs.wait_credit(stop)) {
                            auto chunk=next_chunk();
                            if (!chunk) break;
                            auto job=std::make_shared<EncoderJob>();
                            job->index=submitted++;job->span=chunk->span;
                            job->frames=uint32_t(chunk->samples.size()/model.hop);
                            job->rows=Encoder::time_rows(job->frames);
                            if (!replay.empty()) {
                                if (job->index>=replay.size()) throw std::runtime_error("Core ML replay has too few chunks");
                                validate_replay_entry(replay[job->index],job->index,job->span,job->rows,c.chunker);
                                job->route=replay[job->index].route;
                            }
                            if (!job->frames || job->frames>AneEncoder::mel_bucket) throw std::runtime_error("audio chunk outside Core ML bucket");
                            pcm_digest.append(chunk->samples.data(),chunk->samples.size_bytes());
                            samples=chunk->span.end;
                            min_m=std::min(min_m,job->frames);max_m=std::max(max_m,job->frames);
                            min_t=std::min(min_t,job->rows);max_t=std::max(max_t,job->rows);
                            job->features.resize(size_t(job->frames)*model.mels);
                            if (adaptive && replay.empty() && job->index<EncoderQueue::window && !pacing.yielding()) {
                                // The reader reuses its ring. Each task owns its samples.
                                auto input=own_samples(chunk->samples);
                                preparing.push_back(std::async(std::launch::async,[&mel,job,input=std::move(input)] {
                                    const auto now=Clock::now();
                                    mel.compute(input,job->features);
                                    return std::pair{job,milliseconds(now)};
                                }));
                                publish(submitted==EncoderQueue::window ? 0 : 3);
                            } else {
                                // Drain in order before moving from parallel to serial Mel.
                                publish(0);
                                const auto now=Clock::now();
                                mel.compute(chunk->samples,job->features);
                                const auto elapsed=milliseconds(now);
                                mel_ms+=elapsed;
                                jobs.enqueue(std::move(job));
                                pacing.yield_cpu(elapsed);
                            }
                        }
                        publish(0);
                        jobs.finish_producer();
                    } catch (...) {jobs.finish_producer(std::current_exception());}
                }
            });
            std::jthread ane_worker([&](std::stop_token stop) {
                if (!package.ready()) {
                    ane_failure=package.error;
                    ++ane_fallbacks;
                    jobs.disable_ane();
                    return;
                }
                std::unique_ptr<AneEncoder> ane;
                try {
                    ane=reused_ane ? std::move(session.ane) : loading.valid() ? loading.get() : load_ane();
                    if (!reused_ane) coreml_load_footprint=ane->load_footprint_delta();
                    coreml_loaded=true;
                } catch (const std::exception& e) {
                    coreml_load_window.second=Clock::now();
                    ane_failure=e.what();++ane_fallbacks;
                }
                coreml_load_ms=std::chrono::duration<double,std::milli>(coreml_load_window.second-coreml_load_window.first).count();
                if (!ane) {jobs.disable_ane();return;}
                jobs.ane_loaded();
                auto run_request=[&](size_t request) {
                    while (auto job=jobs.claim_ane(stop)) @autoreleasepool {
                        AnePrediction result;
                        try {
                            result=ane->predict(job->features,job->frames,false,request);
                        } catch (const std::exception& e) {
                            jobs.retry_on_gpu(std::move(job));
                            std::lock_guard lock(ane_stats);
                            ++ane_fallbacks;
                            if (ane_failure.empty()) ane_failure=e.what();
                            break;
                        }
                        {
                            std::lock_guard lock(ane_stats);
                            ane_windows.emplace_back(result.predict_start,result.predict_end);
                            if (result.predict_start<first_prediction) {
                                first_prediction=result.predict_start;ane_first_predict_ms=result.predict_ms;
                            }
                            ++ane_jobs;ane_valid_rows+=job->rows;
                            ane_predict_ms+=result.predict_ms;ane_convert_ms+=result.convert_ms;
                            ane_footprint_peak=std::max(ane_footprint_peak,result.observed_footprint);
                        }
                        job->work_start=result.predict_start;job->work_end=result.predict_end;
                        job->encoded=std::move(result.rows);
                        jobs.finish(std::move(job),EncoderJob::Owner::ane);
                    }
                };
                if (c.ane_inflight==2) {
                    std::jthread second([&]{run_request(1);});
                    run_request(0);
                    second.join();
                } else {
                    run_request(0);
                }
                if (resident && !ane_fallbacks) session.ane=std::move(ane);
            });
            if (replay.empty()) pacing.start_meter(session.meter,resident!=nullptr);
            auto encode_pack=[&](const std::vector<EncoderQueue::Job>& selected) {
                const auto upload=Clock::now();
                uint32_t total=0;
                for (const auto& job:selected) total+=job->rows;
                auto rows=scratch.floats(size_t(total)*model.d);
                const auto mark=scratch.mark();
                std::vector<Encoder::Input> input;
                for (const auto& job:selected) {
                    auto mel_gpu=scratch.floats(job->features.size());
                    std::memcpy(mel_gpu.contents(),job->features.data(),mel_gpu.bytes);
                    input.push_back({mel_gpu,job->frames});
                }
                encoder_copy_ms+=milliseconds(upload);
                counters.stage("encoder");
                const auto tick=Clock::now();
                const auto gpu=encoder.run_batch(scratch,input,rows,mark,"encoder_pack");
                const auto done=Clock::now();
                enc_gpu+=gpu;
                enc_ms+=std::chrono::duration<double,std::milli>(done-tick).count();
                gpu_windows.emplace_back(tick,done);
                if (adaptive) {
                    pacing.encoded+=selected.size();
                    pacing.encoded_rows+=total;
                    pacing.encoded_ms+=gpu;
                }
                if (!adaptive) jobs.note_metal(gpu/selected.size());
                const auto download=Clock::now();
                const auto* data=static_cast<const float*>(rows.contents());
                for (auto& job:selected) {
                    const size_t size=size_t(job->rows)*model.d;
                    job->encoded.assign(data,data+size);data+=size;
                    job->work_start=tick;job->work_end=done;
                    ++metal_jobs;metal_valid_rows+=job->rows;
                    jobs.finish(job,EncoderJob::Owner::gpu);
                }
                encoder_copy_ms+=milliseconds(download);
                largest_enc_batch=std::max(largest_enc_batch,uint32_t(selected.size()));
                ++encoder_packs[selected.size()];
                scratch.rewind(0);
            };
            std::future<void> residency;
            const auto sample_decode=[&]{counters.residency("first_hybrid_decode",weights.resident_bytes());};
            auto supply=[&](std::span<const uint32_t> free) -> size_t {
                for (;;) {
                    auto result=jobs.take_ready(free.size());
                    if (const auto open=free.size()-result.size();open) {
                        EncoderRates::Plan plan{};
                        auto selected=jobs.claim_gpu(enc_limit,concurrent,active+result.size(),open,&plan);
                        if (c.bench && plan.grant) forecasts.emplace_back(since_start(Clock::now()),plan);
                        if (!selected.empty()) encode_pack(selected);
                        for (auto& job:jobs.take_ready(open)) result.push_back(std::move(job));
                    }
                    if (!result.empty()) {
                        const auto copy_tick=Clock::now();
                        std::vector<CrossCache*> targets;
                        uint32_t rows_count=0;
                        for (auto& job:result) rows_count+=job->rows;
                        auto rows=scratch.floats(size_t(rows_count)*model.d);
                        auto* destination=static_cast<float*>(rows.contents());
                        for (size_t i=0;i<result.size();++i) {
                            auto& job=result[i];
                            const auto slot=free[i];
                            auto& cache=storage[slot];
                            cache.frames=job->rows;
                            targets.push_back(&cache);pool[slot]=cache;slot_jobs[slot]=job;
                            std::memcpy(destination,job->encoded.data(),job->encoded.size()*sizeof(float));
                            destination+=job->encoded.size();
                            std::vector<float>().swap(job->encoded);
                        }
                        const auto tick=Clock::now();
                        mel_wait_ms+=milliseconds(copy_tick);
                        counters.stage("cross");
                        cross_gpu+=decoder.prepare_batch(scratch,rows,targets,arena.storage(),reuse_upload);
                        cross_ms+=milliseconds(tick);gpu_windows.emplace_back(tick,Clock::now());
                        scratch.rewind(0);
                        active+=result.size();largest_batch=std::max(largest_batch,uint32_t(active));
                        if (adaptive) pacing.admitted+=result.size();
                        gpu_peak=std::max(gpu_peak,device.gpu.currentAllocatedSize);
                        if (c.bench && index<batch_limit) {
                            if (adaptive && replay.empty()) {
                                // Sample the same admissions on a single CPU task. Only
                                // this task appends to the sample vector during decoding.
                                if (residency.valid()) residency.get();
                                residency=std::async(std::launch::async,sample_decode);
                            } else sample_decode();
                        }
                        counters.stage("decode");
                        return result.size();
                    }
                    if (active || jobs.drained()) {counters.stage("decode");return 0;}
                    const auto tick=Clock::now();
                    jobs.await_supply(enc_limit,concurrent,free.size());
                    starvation_ms+=milliseconds(tick);++starvation_events;
                }
            };
            double decode_service=0;
            size_t decode_samples=0;
            auto complete=[&](uint32_t slot,DecodeResult decoded) {
                const auto tick=Clock::now();
                auto job=std::move(slot_jobs[slot]);
                if (adaptive) {
                    pacing.retired(decoded.decisions);
                    last_decode=tick;
                }
                --active;dec_gpu+=decoded.gpu_ms;
                decode_service+=decoded.gpu_ms;
                if (!adaptive && ++decode_samples==8) {
                    jobs.note_decode(decode_service/decode_samples);
                    decode_service=0;decode_samples=0;
                }
                if (!replay.empty() && job->used_ane!=(job->route==EncoderJob::Route::ane))
                    throw std::runtime_error("Core ML routing replay changed backend at chunk "+std::to_string(job->index));
                if (trace) {
                    std::ostringstream row;
                    row<<"{\"chunk_index\":"<<job->index<<",\"backend\":\""<<(job->used_ane?"ane":"metal")<<"\""
                       <<",\"retried\":"<<(job->retried?"true":"false")
                       <<",\"start_sample\":"<<job->span.start<<",\"end_sample\":"<<job->span.end
                       <<",\"chunker\":"<<json_string(c.chunker)
                       <<",\"valid_rows\":"<<job->rows<<",\"padded_rows\":"<<(job->used_ane ? max_frames-job->rows : 0)
                       <<",\"queue_wait_ms\":"<<since_start(job->claimed_at)-since_start(job->queued_at)
                       <<",\"prediction_start_ms\":"<<since_start(job->work_start)
                       <<",\"prediction_end_ms\":"<<since_start(job->work_end)
                       <<",\"encoder_ready_ms\":"<<since_start(job->ready_at)
                       <<",\"decode_done_ms\":"<<since_start(tick)
                       <<",\"chunk_latency_ms\":"<<since_start(tick)-since_start(job->queued_at)<<'}';
                    routing_trace.emplace(job->index,row.str());
                }
                ordered.emplace(job->index,std::pair{job->span,std::move(decoded)});
                for (;;) {
                    const auto it=ordered.find(index);
                    if (it==ordered.end()) break;
                    const auto& [span,result]=it->second;
                    out.push(span,tokenizer.detok(result.ids),result.ids);
                    token_digest.append(result.ids.data(),result.ids.size()*sizeof(uint32_t));
                    decisions+=result.decisions;emissions+=result.ids.size();
                    ordered.erase(it);++index;jobs.retire();
                }
                export_ms+=milliseconds(tick);
            };
            counters.stage("decode");
            decoder.run_stream(arena,pool,prompt,c.k_step,c.max_new_tokens,supply,complete,{},
                [&](auto begin,auto end){gpu_windows.emplace_back(begin,end);});
            producer.join();ane_worker.join();
            if (active || index!=submitted || !ordered.empty() || !jobs.drained()) throw std::runtime_error("unfinished hybrid decoder stream");
            if (!replay.empty() && replay.size()!=submitted) throw std::runtime_error("Core ML replay has too many chunks");
            if (!replay.empty()) {
                pcm_sha256=pcm_digest.finish();
                validate_replay_pcm(replay,pcm_sha256);
            }
            if (residency.valid()) residency.get();
            ane_peak_inflight=jobs.peak_ane_inflight();
            // Exclude deliberate inter-command gaps from overlap accounting.
            if (adaptive) gpu_windows=std::move(pacing.windows);
            gpu_overlap_ms=overlap_ms(ane_windows,gpu_windows);
            coreml_load_overlap_ms=overlap_ms({coreml_load_window},gpu_windows);
            const auto unioned=union_windows(std::move(ane_windows));
            for (const auto& [begin,end]:unioned)
                ane_busy_ms+=std::chrono::duration<double,std::milli>(end-begin).count();
            if (!unioned.empty()) ane_service_ms=since_start(unioned.back().second)-since_start(unioned.front().first);
            if (profile_store && !ane_fallbacks && pacing.samples>=4 && pacing.encoded_rows &&
                pacing.stats.pressured*10<=pacing.stats.samples &&
                pacing.decoded && !unioned.empty() && last_decode>unioned.back().second)
                learned=pacing.profile(since_start(last_decode)-since_start(unioned.back().second));
            if (trace) {
                std::ostringstream rows;
                std::ofstream trace_file;
                if (trace_path && *trace_path) {
                    trace_file.open(trace_path);
                    if (!trace_file) throw std::runtime_error("cannot write Core ML routing trace");
                }
                bool first=true;
                for (const auto& [chunk,row]:routing_trace) {
                    rows<<(first?"":",")<<row;first=false;
                    if (trace_file.is_open()) trace_file<<row<<'\n';
                }
                if (trace_file.is_open()) {
                    trace_file.close();
                    if (!trace_file) throw std::runtime_error("cannot flush Core ML routing trace");
                }
                ane_route_json=rows.str();
            }
            dec_ms=milliseconds(stream_start)-enc_ms-cross_ms-export_ms-starvation_ms-mel_wait_ms-encoder_copy_ms;
            encoder_scratch_peak=scratch.peak();encoder_scratch_reserved=scratch.capacity();
        } else if (!compact || bounded) {
            const uint32_t max_frames=Encoder::time_rows(model.clip*model.rate/model.hop);
            const auto extra=bounded ? nullptr : std::make_unique<Arena>(device,size_t(enc_limit)*22'000'000+16'000'000);
            auto& scratch=extra ? *extra : arena;
            std::vector<CrossCache> pool(batch_limit),cross_storage;
            std::vector<uint32_t> idle_cache;
            if (!bounded) for (uint32_t i=0;i<cross_slots;++i) {
                cross_storage.push_back(decoder.allocate_cross(arena,max_frames));
                idle_cache.push_back(i);
            }
            // Retain PCM only while a slot can be retried. Re-encode smaller spans
            // from the original audio if greedy decoding loops or exhausts its context.
            // Explicit token limits and reference routes must keep their original stop semantics.
            const bool recover=kv_mode==KvMode::f16 && !c.max_new_tokens;
            std::vector<std::vector<int16_t>> retained(cross_slots);
            std::deque<Pending> retries;
            int64_t next_output=0;
            struct SlotJob {ChunkSpan span;uint32_t cache;};
            struct Job {
                SlotJob job;
                std::vector<int16_t> pcm;
                uint32_t frames,rows;
            };
            std::vector<SlotJob> slot_jobs(batch_limit);
            std::deque<SlotJob> ready;
            std::map<int64_t,std::pair<ChunkSpan,DecodeResult>> ordered;
            size_t submitted=0;
            uint32_t active_slots=0;
            double dispatch_overhead=0;
            bool eof=false;
            const auto stream_start=Clock::now();
            size_t sampled_arena_peak=0;
            struct EncodedJob {SlotJob job;Seq seq;};
            std::deque<EncodedJob> encoded_ready;
            uint32_t encoded_lease=0;
            auto supply_bounded=[&](std::span<const uint32_t> free) -> size_t {
                if (eof && encoded_ready.empty()) return 0;
                arena.reclaim_idle();
                auto pack_arena=[&] {
                    arena.compact_persistent();
                    if (c.bench) sample_memory("bounded_compact");
                    arena.reclaim_idle();
                };
                const bool lookahead=kv_mode==KvMode::b4;
                const size_t max_row_bytes=size_t(max_frames)*model.d*4;
                size_t target=lookahead ? enc_limit : std::min<size_t>(enc_limit,free.size());
                const auto mark=arena.mark();
                auto encoder_credits=[](size_t b) {return std::max(6'500'000+(b-1)*1'350'000,1'000'000+3'400'000*b);};
                if (encoded_ready.empty() && !eof) {
                    while (target) {
                        const size_t cross_credit=std::min(target,free.size())*decoder.cross_bytes(max_frames);
                        const size_t staging=encoder_credits(target);
                        const size_t available=arena.packed_available();
                        const bool physical_credit=!lookahead || !active_slots ||
                            staging+arena.capacity()<=available+encoder_overlap_credit;
                        if (physical_credit && available>=std::max(staging,target*max_row_bytes+cross_credit+2'500'000)) break;
                        --target;
                    }
                    // Give outstanding slots time to free KV rather than launch a one-chunk pack.
                    if (lookahead && active_slots && target<std::min<uint32_t>(3,enc_limit)) return 0;
                    if (!target) {
                        if (!active_slots) throw std::runtime_error("Nano encoder admission failed with an empty slot pool");
                        return 0;
                    }
                    const auto staging=encoder_credits(target);
                    const auto minimum=std::max(staging,
                        target*max_row_bytes+std::min(target,free.size())*decoder.cross_bytes(max_frames)+2'500'000);
                    if (arena.available()<minimum) pack_arena();
                    encoded_lease=arena.acquire(target*max_row_bytes,ArenaUse::queued_encoder);
                    const auto encoded=arena.lease(encoded_lease);
                    arena.transient_limit(mark+encoder_credits(target)-target*max_row_bytes);
                    std::vector<Seq> sequences;
                    uint32_t rows=0;
                    for (size_t i=0;i<target;++i) {
                        auto chunk=next_chunk();
                        if (!chunk) {eof=true;break;}
                        const auto frames=uint32_t(chunk->samples.size()/model.hop);
                        if (!frames) throw std::runtime_error("audio chunk has fewer than 160 samples");
                        const auto count=Encoder::time_rows(frames);
                        encoded_ready.push_back({{chunk->span,0},{rows,count}});
                        ++submitted;
                        pcm_digest.append(chunk->samples.data(),chunk->samples.size_bytes());
                        samples=chunk->span.end;
                        min_m=std::min(min_m,frames);max_m=std::max(max_m,frames);
                        min_t=std::min(min_t,count);max_t=std::max(max_t,count);
                        arena.category(ArenaUse::frontend);
                        const auto input=arena.floats(size_t(frames)*model.mels);
                        const auto audio_mark=arena.mark();
                        const auto emphasized=arena.floats(chunk->samples.size()+512);
                        auto tick=Clock::now();
                        mel.compute(chunk->samples,{static_cast<float*>(input.contents()),size_t(frames)*model.mels},
                                    {static_cast<float*>(emphasized.contents()),chunk->samples.size()+512});
                        if (c.bench) sample_memory("bounded_frontend");
                        arena.rewind(audio_mark);
                        const auto mel_time=milliseconds(tick);
                        mel_ms+=mel_time;mel_wait_ms+=mel_time;
                        tick=Clock::now();
                        arena.category(ArenaUse::subsample);
                        counters.stage("encoder");
                        enc_gpu+=encoder.subsample_one(arena,{input,frames},encoded.sub(size_t(rows)*model.d*4,size_t(count)*model.d*4));
                        if (c.bench) sample_memory("bounded_subsample");
                        enc_ms+=milliseconds(tick);
                        arena.rewind(mark);
                        arena.reclaim_idle();
                        sequences.push_back({rows,count});rows+=count;
                    }
                    if (!sequences.empty()) {
                        const auto tick=Clock::now();
                        const auto diagnostic=sequences.size()==enc_limit ? "encoder_pack" : eof ? "encoder_final_partial" : "";
                        const size_t layers_per_command=lookahead && !c.bench_families && sequences.size()>=3 ? 8 : 0;
                        enc_gpu+=encoder.run_bounded(arena,sequences,encoded,diagnostic,layers_per_command);
                        if (c.bench) sample_memory("bounded_encoder");
                        enc_ms+=milliseconds(tick);
                        ++encoder_packs[sequences.size()];
                        queued_rows_peak=std::max(queued_rows_peak,size_t(rows));
                        largest_enc_batch=std::max(largest_enc_batch,uint32_t(sequences.size()));
                    } else {
                        arena.release(encoded_lease);
                        encoded_lease=0;
                    }
                    arena.transient_limit(arena.capacity());
                    arena.reclaim_idle();
                }
                std::vector<Seq> sequences;
                std::vector<CrossCache> prepared;
                const auto tick=Clock::now();
                for (size_t i=0;i<free.size() && !encoded_ready.empty();++i) {
                    const auto& job=encoded_ready.front();
                    const auto need=decoder.cross_bytes(job.seq.length)+2'500'000;
                    if (arena.available()<need) {
                        if (arena.packed_available()<need) break;
                        pack_arena();
                    }
                    auto cache=decoder.allocate_cross(arena,job.seq.length);
                    pool[free[i]]=cache;prepared.push_back(std::move(cache));
                    slot_jobs[free[i]]=job.job;
                    sequences.push_back(job.seq);
                    encoded_ready.pop_front();
                }
                if (!sequences.empty()) {
                    counters.stage("cross");
                    cross_gpu+=decoder.prepare_bounded(arena,arena.lease(encoded_lease),sequences,prepared);
                    if (c.bench) sample_memory("bounded_cross_setup");
                    cross_ms+=milliseconds(tick);
                    if (encoded_ready.empty()) {arena.release(encoded_lease);encoded_lease=0;}
                    else {
                        const auto consumed=encoded_ready.front().seq.offset;
                        arena.trim_queue_prefix(encoded_lease,size_t(consumed)*model.d*sizeof(float));
                        for (auto& pending:encoded_ready) pending.seq.offset-=consumed;
                    }
                    active_slots+=uint32_t(sequences.size());
                    largest_batch=std::max(largest_batch,active_slots);
                } else if (!encoded_ready.empty() && !active_slots) {
                    throw std::runtime_error("Nano decoder has no cross-cache credits for queued encoder rows");
                }
                arena.transient_limit(arena.capacity());
                arena.rewind(mark);
                arena.reclaim_idle();
                arena.category(ArenaUse::state);
                gpu_peak=std::max(gpu_peak,device.gpu.currentAllocatedSize);
                if (c.bench && !sequences.empty() && sampled_arena_peak<arena.peak()) {
                    sampled_arena_peak=arena.peak();
                    sample_memory("bounded_refill");counters.residency("nano_refill_peak",weights.resident_bytes());
                }
                return sequences.size();
            };
            auto supply=[&](std::span<const uint32_t> free) -> size_t {
                const auto entry=Clock::now();
                const auto stages_before=mel_wait_ms+enc_ms+cross_ms;
                if (bounded) {
                    const auto admitted=supply_bounded(free);
                    dispatch_overhead+=milliseconds(entry)-(mel_wait_ms+enc_ms+cross_ms-stages_before);
                    counters.stage("decode");
                    return admitted;
                }
                const auto wanted=free.size()>ready.size() ? free.size()-ready.size() : 0;
                const auto pack_target=((wanted+enc_limit-1)/enc_limit)*enc_limit;
                std::vector<Job> jobs;
                while (jobs.size()<pack_target && !idle_cache.empty()) {
                    Pending source;
                    if (!retries.empty()) {
                        source=std::move(retries.front());
                        retries.pop_front();
                    } else {
                        if (eof || submitted-index>=2*batch_limit) break;
                        auto input=next_chunk();
                        if (!input) {eof=true;break;}
                        pcm_digest.append(input->samples.data(),input->samples.size_bytes());
                        samples=input->span.end;
                        source={input->span,own_samples(input->samples)};
                    }
                    const auto frames=uint32_t(source.pcm.size()/model.hop);
                    if (!frames) throw std::runtime_error("chunk "+std::to_string(submitted)+": fewer than 160 samples");
                    const auto rows=Encoder::time_rows(frames);
                    const auto cache=idle_cache.back();
                    idle_cache.pop_back();
                    cross_storage[cache].frames=rows;
                    // Every retry shortens the input. Avoid retrying very short utterances.
                    cross_storage[cache].retryable=recover && source.pcm.size()>=4*model.rate;
                    jobs.push_back({{source.span,cache},std::move(source.pcm),frames,rows});
                    ++submitted;
                    min_m=std::min(min_m,frames);max_m=std::max(max_m,frames);
                    min_t=std::min(min_t,rows);max_t=std::max(max_t,rows);
                }
                for (const auto& job:jobs) ready.push_back(job.job);
                std::ranges::stable_sort(jobs,{},&Job::rows);
                auto make_features=[&](size_t first) {
                    const auto tick=Clock::now();
                    std::vector<std::vector<float>> result;
                    const auto end=std::min(first+enc_limit,jobs.size());
                    for (size_t i=first;i<end;++i) {
                        const auto& job=jobs[i];
                        auto& row=result.emplace_back(size_t(job.frames)*model.mels);
                        mel.compute(job.pcm,row);
                    }
                    return std::pair{std::move(result),milliseconds(tick)};
                };
                using Features=decltype(make_features(0));
                std::future<Features> pending;
                for (size_t first=0;first<jobs.size();first+=enc_limit) {
                    @autoreleasepool {
                        const auto group=std::span(jobs).subspan(first,std::min<size_t>(enc_limit,jobs.size()-first));
                        uint32_t rows=0;
                        for (const auto& job:group) rows+=job.rows;
                        auto encoded=scratch.floats(size_t(rows)*model.d);
                        const auto mark=scratch.mark();
                        std::vector<Encoder::Input> features;
                        std::vector<CrossCache*> targets;
                        auto tick=Clock::now();
                        auto [prepared,elapsed]=pending.valid() ? pending.get() : make_features(first);
                        mel_ms+=elapsed;
                        mel_wait_ms+=milliseconds(tick);
                        if (first+enc_limit<jobs.size() && !pacing.yielding())
                            pending=std::async(std::launch::async,make_features,first+enc_limit);
                        for (size_t i=0;i<group.size();++i) {
                            const auto& job=group[i];
                            auto input=scratch.floats(prepared[i].size());
                            std::memcpy(input.contents(),prepared[i].data(),prepared[i].size()*sizeof(float));
                            features.push_back({input,job.frames});
                            targets.push_back(&cross_storage[job.job.cache]);
                        }
                        tick=Clock::now();
                        counters.stage("encoder");
                        const auto diagnostic=group.size()==enc_limit ? "encoder_pack" :
                            eof && first+group.size()==jobs.size() ? "encoder_final_partial" : "";
                        enc_gpu+=encoder.run_batch(scratch,features,encoded,mark,diagnostic);
                        enc_ms+=milliseconds(tick);
                        ++encoder_packs[group.size()];
                        largest_enc_batch=std::max(largest_enc_batch,uint32_t(group.size()));
                        if (c.bench && first==0 && submitted==jobs.size())
                            counters.residency("first_encoder",weights.resident_bytes());
                        tick=Clock::now();
                        counters.stage("cross");
                        cross_gpu+=decoder.prepare_batch(scratch,encoded,targets,arena.storage());
                        cross_ms+=milliseconds(tick);
                        scratch.rewind(0);
                    }
                }
                for (auto& job:jobs) if (cross_storage[job.job.cache].retryable)
                    retained[job.job.cache]=std::move(job.pcm);
                if (c.bench && !jobs.empty() && submitted<=batch_limit*2) {
                    memory.sample();
                    counters.residency(submitted<=batch_limit ? "initial_slot_pool" : "refill",weights.resident_bytes());
                }
                const size_t admitted=std::min(free.size(),ready.size());
                for (size_t i=0;i<admitted;++i) {
                    const auto slot=free[i];
                    slot_jobs[slot]=ready.front();
                    pool[slot]=cross_storage[ready.front().cache];
                    ready.pop_front();
                }
                active_slots+=uint32_t(admitted);
                largest_batch=std::max(largest_batch,active_slots);
                gpu_peak=std::max(gpu_peak,device.gpu.currentAllocatedSize);
                dispatch_overhead+=milliseconds(entry)-(mel_wait_ms+enc_ms+cross_ms-stages_before);
                counters.stage("decode");
                return admitted;
            };
            auto complete=[&](uint32_t slot,DecodeResult decoded) {
                const auto tick=Clock::now();
                const auto job=slot_jobs[slot];
                if (c.bench && bounded) sample_memory("bounded_decode");
                if (bounded) arena.release(pool[slot].lease);
                else idle_cache.push_back(job.cache);
                --active_slots;
                gpu_peak=std::max(gpu_peak,device.gpu.currentAllocatedSize);
                dec_gpu+=decoded.gpu_ms;
                if (pool[slot].retryable) {
                    auto audio=std::move(retained[job.cache]);
                    // Only a model-selected EOS contributes a decision without an emitted ID.
                    if (decoded.decisions==decoded.ids.size()) {
                        // Split near the midpoint at a quiet 200 ms window. Reuse the
                        // normal batch queue, including after input EOF. Hash PCM once.
                        const auto cut=chunk_length_s2(audio,audio.size()*3/5,audio.size()/5);
                        const auto mid=job.span.start+int64_t(cut);
                        retries.push_back({{job.span.start,mid},{audio.begin(),audio.begin()+cut}});
                        retries.push_back({{mid,job.span.end},{audio.begin()+cut,audio.end()}});
                        --submitted; // Retire the failed attempt before admitting its children.
                        ++retry_splits;
                        retry_decisions+=decoded.decisions;
                        return;
                    }
                }
                ordered.emplace(job.span.start,std::pair{job.span,std::move(decoded)});
                for (;;) {
                    const auto it=ordered.find(next_output);
                    if (it==ordered.end()) break;
                    const auto& [span, result]=it->second;
                    out.push(span,tokenizer.detok(result.ids),result.ids);
                    token_digest.append(result.ids.data(),result.ids.size()*sizeof(uint32_t));
                    decisions+=result.decisions;emissions+=result.ids.size();
                    next_output=span.end;
                    ordered.erase(it);++index;
                }
                export_ms+=milliseconds(tick);
            };
            counters.stage("decode");
            decoder.run_stream(arena,pool,prompt,c.k_step,c.max_new_tokens,supply,complete);
            dec_ms=milliseconds(stream_start)-mel_wait_ms-enc_ms-cross_ms-export_ms-dispatch_overhead;
            if (!bounded) {encoder_scratch_peak=scratch.peak();encoder_scratch_reserved=scratch.capacity();}
            if (!retries.empty() || !ready.empty() || !encoded_ready.empty() || !ordered.empty() ||
                active_slots!=0 || index!=submitted || next_output!=samples)
                throw std::runtime_error("unfinished decoder output ordering");
        } else while (auto chunk=next_chunk()) {
            @autoreleasepool {
                const auto frames=uint32_t(chunk->samples.size()/model.hop);
                if (!frames) throw std::runtime_error("chunk "+std::to_string(index)+": fewer than 160 samples");
                const auto rows=Encoder::time_rows(frames);
                pcm_digest.append(chunk->samples.data(),chunk->samples.size_bytes());
                samples=chunk->span.end;
                min_m=std::min(min_m,frames);max_m=std::max(max_m,frames);
                min_t=std::min(min_t,rows);max_t=std::max(max_t,rows);
                try {
                    auto encoded=arena.take_tail(size_t(rows)*model.d*sizeof(float));
                    const auto mel_mark=arena.mark();
                    auto features=arena.floats(size_t(frames)*model.mels);
                    const auto audio_mark=arena.mark();
                    const auto emphasized_count=chunk->samples.size()+512;
                    const auto emphasized=arena.floats(emphasized_count);
                    auto tick=Clock::now();
                    mel.compute(chunk->samples,{static_cast<float*>(features.contents()),size_t(frames)*model.mels},
                                {static_cast<float*>(emphasized.contents()),emphasized_count});
                    arena.rewind(audio_mark);
                    const auto elapsed=milliseconds(tick);
                    mel_ms+=elapsed;
                    mel_wait_ms+=elapsed;
                    tick=Clock::now();
                    counters.stage("encoder");
                    enc_gpu+=encoder.run(arena,features,encoded,frames,mel_mark);
                    enc_ms+=milliseconds(tick);
                    ++encoder_packs[1];
                    if (c.bench && index==0)
                        counters.residency("first_encoder",weights.resident_bytes());

                    // Retire the encoder workspace before reserving cross and self KV.
                    arena.rewind(mel_mark);
                    const auto cache=decoder.allocate_cross(arena,rows);
                    const auto cache_mark=arena.mark();
                    tick=Clock::now();
                    counters.stage("cross");
                    cross_gpu+=decoder.prepare(arena,encoded,cache);
                    cross_ms+=milliseconds(tick);
                    arena.rewind(cache_mark);
                    arena.release_tail();
                    tick=Clock::now();
                    counters.stage("decode");
                    const auto decoded=decoder.run(arena,cache,prompt,c.k_step,c.max_new_tokens);
                    dec_ms+=milliseconds(tick);
                    dec_gpu+=decoded.gpu_ms;

                    tick=Clock::now();
                    out.push(chunk->span,tokenizer.detok(decoded.ids),decoded.ids);
                    token_digest.append(decoded.ids.data(),decoded.ids.size()*sizeof(uint32_t));
                    decisions+=decoded.decisions;emissions+=decoded.ids.size();
                    export_ms+=milliseconds(tick);
                } catch (const std::exception& error) {
                    throw std::runtime_error("chunk "+std::to_string(index)+": "+error.what());
                }
                ++index;
                largest_enc_batch=largest_batch=1;
                if (c.bench && index<=2)
                    counters.residency(index==1 ? "first_decode" : "steady_decode",weights.resident_bytes());
                arena.rewind(0);
                gpu_peak=std::max(gpu_peak,device.gpu.currentAllocatedSize);
                if (c.bench) memory.sample();
            }
        }
        if (!index) throw std::runtime_error("input contains no PCM samples");
        auto t=Clock::now();
        out.finish_text(c.language);
        export_ms+=milliseconds(t);
        sample_memory("shutdown");
        if (c.bench) counters.residency("shutdown",weights.resident_bytes());
        const std::string prefix="cohere_transcribe_v2.";
        const auto mode=c.mode.empty() ? (model.gguf.has(prefix+"transcript_modes") ?
            model.gguf.strings(prefix+"transcript_modes") : std::vector<std::string_view>{}) : std::vector<std::string_view>{};
        std::set<std::string_view> formats;
        for (const auto& [key,tensor]:model.gguf.tensors())
            if (!key.starts_with("ctc.") && !key.starts_with("ts.") && !key.starts_with("wb.")) formats.insert(type_name(tensor.type));
        std::ostringstream json;
        json.precision(10);
        if (pcm_sha256.empty()) pcm_sha256=pcm_digest.finish();
        json<<"{\n  \"schema_version\":1,\"status\":\"complete\",\"engine\":\"PaceTranscribe\",\n  \"arguments\":[";
        for (size_t i=0;i<c.arguments.size();++i) json<<(i?",":"")<<json_string(c.arguments[i]);
        json<<"],\n  \"input\":"<<json_string(c.input.string())<<",\"source_url\":"<<json_string(c.source)
            <<",\"pcm_samples\":"<<samples<<",\"pcm_sha256\":"<<json_string(pcm_sha256)
            <<",\"audio_decoder\":"<<json_string(std::string(pcm.decoder()))
            <<",\"ffmpeg_used\":false,\"ffmpeg_version\":\"\""
            <<",\n  \"model\":"<<json_string(c.model.string())<<",\"model_name\":"<<json_string(model_name)
            <<",\"model_sha256\":"<<json_string(model_hash.value)<<",\"model_bytes\":"<<model.gguf.mapping()->size()
            <<",\"projection_layout\":{\"fused_qkv_groups\":"<<fused_qkv<<",\"total_qkv_groups\":"<<qkv_groups
            <<",\"fused_ffn_groups\":"<<fused_ffn<<",\"total_ffn_groups\":"<<groups<<"}"
            <<",\"gguf_architecture\":\"cohere-transcribe-v2\",\"gguf_types\":[";
        bool first=true;
        for (auto format:formats) {json<<(first?"":",")<<json_string(format);first=false;}
        json<<"],\n  \"os\":"<<json_string(os_version())<<",\"gpu\":"<<json_string(device.name())
            <<",\"engine_sha256\":"<<json_string(engine_hash.value)<<",\"host_compiler\":"<<json_string(__clang_version__)
            <<",\"digest_cache_hits\":{\"model\":"<<(model_hash.hit?"true":"false")
            <<",\"engine\":"<<(engine_hash.hit?"true":"false")<<"}"
            <<",\"resident\":"<<(resident?"true":"false")
            <<",\"shader_revision\":"<<json_string(Pipelines::revision())
            <<",\"shader_archive_hits\":"<<pipes.hits()
            <<",\"shader_pipeline_count\":"<<pipes.size()
            <<",\"shader_precompiled\":"<<(pipes.precompiled()?"true":"false")
            <<",\"backend\":"<<json_string(ane_jobs ? "Metal+CoreML" : "Metal")<<",\"ane\":"<<(ane_jobs?"true":"false")
            <<",\"align\":\"none\",\"profile\":"<<json_string(c.profile)<<",\"chunker\":"<<json_string(c.chunker)
            <<",\"nano_arena_slots\":"<<c.nano_arena<<",\"materialize_logits\":"<<(c.materialize_logits?"true":"false")
            <<",\"precision\":"<<json_string(kv_mode==KvMode::b4 ? "fp32-accumulation-cross-q8-self-f16" :
                 kv_mode==KvMode::b8 ? "fp32-accumulation-cross-q4-self-q8" :
                 kv_mode==KvMode::f16 ? "fp32-accumulation-row-scaled-encoder-swiglu-cross-f16-self-f16" :
                 "fp32-accumulation-row-scaled-encoder-swiglu-cross-f32-self-f16")
            <<",\n  \"language\":"<<json_string(c.language)<<",\"transcript_mode\":"
            <<json_string(c.mode.empty()?(mode.empty()?"verbatim":mode.front()):std::string_view(c.mode))<<",\"prompt_ids\":[";
        for (size_t i=0;i<prompt.size();++i) json<<(i?",":"")<<prompt[i];
        json<<"],\"chunks\":"<<index<<",\"mel_frames_min\":"<<min_m<<",\"mel_frames_max\":"<<max_m
            <<",\"encoder_frames_min\":"<<min_t<<",\"encoder_frames_max\":"<<max_t
            <<",\"retry_splits\":"<<retry_splits<<",\"retry_decisions\":"<<retry_decisions
            <<",\"emitted_tokens\":"<<emissions<<",\"decisions\":"<<decisions
            <<",\"token_ids_u32le_sha256\":"<<json_string(token_digest.finish())
            <<",\"requested_enc_batch\":"<<c.enc_batch<<",\"requested_dec_batch\":"<<dec_batch
            <<",\"effective_enc_batch\":"<<largest_enc_batch<<",\"effective_dec_batch\":"<<largest_batch<<",\"k_step\":"<<c.k_step
            <<",\n  \"files\":[\"transcript.txt\",\"run.json\""<<(c.segments?",\"reading.md\",\"segments.jsonl\"":"")
            <<(c.bench?",\"token_ids.u32le\"":"")<<"],"
            <<"\n  \"memory_bytes\":{\"peak_rss\":"<<memory.peak_rss
            <<",\"peak_footprint\":"<<memory.peak_footprint<<",\"sampled_footprint\":"<<memory.peak_sampled
            <<",\"arena_reserved\":"<<arena.capacity()<<",\"arena_live_peak\":"<<arena.peak()
            <<",\"encoder_scratch_reserved\":"<<encoder_scratch_reserved
            <<",\"encoder_scratch_live_peak\":"<<encoder_scratch_peak
            <<",\"folded_bank\":"<<folded<<",\"mapped_weight_views\":"<<weights.view_bytes()
            <<",\"alignment_heads_skipped\":"<<model.alignment_head_bytes<<",\"metal_allocated_sampled_peak\":"<<gpu_peak<<"},"
            <<"\n  \"timing_ms\":{\"startup\":"<<startup<<",\"shader\":"<<shader_ms<<",\"model_sha256\":"<<hash_ms
            <<",\"engine_sha256\":"<<exe_hash_ms<<",\"mel\":"<<mel_ms<<",\"mel_wait\":"<<mel_wait_ms<<",\"encoder\":"<<enc_ms<<",\"cross_setup\":"<<cross_ms
            <<",\"decode\":"<<dec_ms<<",\"export\":"<<export_ms<<",\"total\":"<<milliseconds(start);
        if (c.bench) json<<",\"gpu_encoder\":"<<enc_gpu<<",\"gpu_cross_setup\":"<<cross_gpu<<",\"gpu_decoder\":"<<dec_gpu;
        json<<"}";
        if (c.bench) json<<",\n  \"counters\":"<<counters.json();
        if (c.bench) {
            json<<",\n  \"footprint_high_water_stages\":[";
            bool first_sample=true;
            for (const auto& [stage,bytes]:footprint_peak_stages) {
                json<<(first_sample?"":",")<<"{\"stage\":"<<json_string(stage)<<",\"bytes\":"<<bytes<<'}';
                first_sample=false;
            }
            json<<']';
        }
        if (bounded) json<<",\n  \"unified_arena_bytes\":"<<arena.telemetry_json()
                         <<",\"encoder_overlap_credit_bytes\":"<<(kv_mode==KvMode::b4?encoder_overlap_credit:0);
        json<<",\n  \"encoder_pack_counts\":[";
        for(size_t i=0;i<encoder_packs.size();++i) json<<(i?",":"")<<encoder_packs[i];
        json<<"],\"queued_encoder_rows_peak\":"<<queued_rows_peak;
        json<<",\n  \"pace\":{\"mode\":"<<json_string(c.pace)<<",\"wait_ms\":"<<pacing.wait_ms;
        json<<",\"cpu_wait_ms\":"<<pacing.cpu_wait_ms;
        pacing.stats.write(json);
        json<<'}';
        if (adaptive) {
            json<<",\n  \"ane_pacing\":{\"samples\":"<<pacing.samples<<",\"wait_ms\":"<<pacing.wait_ms;
            if (pacing.power_samples) json<<",\"gpu_power_samples\":"<<pacing.power_samples;
            json<<",\"profile_loaded\":"<<(pacing.seeded() ? "true" : "false");
            if (pacing.encoder_bytes())
                json<<",\"encoder_matrix_bytes\":"<<pacing.encoder_bytes()
                    <<",\"decoder_step_matrix_bytes\":"<<pacing.decoder_bytes();
            if (learned) json<<",\"learned\":{\"service_ms\":"<<learned->service_ms
                <<",\"metal_ms_row\":"<<learned->metal_ms_row<<",\"decode_ms\":"<<learned->decode_ms
                <<",\"tail_ms\":"<<learned->tail_ms<<",\"encode_duty\":"<<learned->encode_duty
                <<",\"decode_duty\":"<<learned->decode_duty<<",\"active_watts\":"<<learned->active_watts
                <<",\"interference\":"<<learned->interference<<"}";
            if (!forecasts.empty()) {
                json<<",\"forecasts\":[";
                bool first=true;
                for (const auto& [ms,plan]:forecasts) {
                    json<<(first?"":",")<<"{\"time_ms\":"<<ms<<",\"ane_left_ms\":"<<plan.ane_left_ms
                        <<",\"gpu_left_ms\":"<<plan.gpu_left_ms<<",\"metal_left\":"<<plan.metal_left
                        <<",\"grant\":"<<plan.grant<<",\"gpu_watts\":"<<plan.gpu_watts
                        <<",\"delivery_ms\":"<<plan.delivery_ms<<",\"encode_duty\":"<<plan.encode_duty
                        <<",\"decode_duty\":"<<plan.decode_duty<<",\"metal_ms\":"<<plan.metal_ms
                        <<",\"decode_ms\":"<<plan.decode_ms<<",\"tail_ms\":"<<plan.tail_ms
                        <<",\"interference_ms\":"<<plan.interference_ms<<",\"gain_ms\":"<<plan.gain_ms<<"}";
                    first=false;
                }
                json<<']';
            }
            json<<'}';
        }
        if (mixed) json<<",\n  \"coreml_encoder\":{\"mode\":"<<json_string(c.ane==AneMode::encoder_only?"encoder_only":"concurrent")
            <<",\"model_directory\":"<<json_string(package.directory.string())<<",\"compute_units\":\"cpuAndNeuralEngine\""
            <<",\"package_status\":"<<json_string(package.status)<<",\"package_log\":"<<json_string(package.log.string())
            <<",\"requested_inflight\":"<<c.ane_inflight<<",\"peak_inflight\":"<<ane_peak_inflight
            <<",\"coreml_jobs\":"<<ane_jobs<<",\"metal_jobs\":"<<metal_jobs<<",\"coreml_valid_rows\":"<<ane_valid_rows
            <<",\"metal_valid_rows\":"<<metal_valid_rows<<",\"coreml_padded_rows\":"<<ane_jobs*AneEncoder::row_bucket-ane_valid_rows
            <<",\"gpu_fallbacks\":"<<ane_fallbacks<<",\"coreml_failure\":"<<json_string(ane_failure)
            <<",\"reused\":"<<(reused_ane?"true":"false")
            <<",\"load_ms\":"<<coreml_load_ms<<",\"load_gpu_overlap_ms\":"<<coreml_load_overlap_ms
            <<",\"warmup_first_predict_ms\":"<<ane_first_predict_ms<<",\"predict_ms\":"<<ane_predict_ms
            <<",\"service_span_ms\":"<<ane_service_ms<<",\"prediction_union_ms\":"<<ane_busy_ms
            <<",\"convert_ms\":"<<ane_convert_ms<<",\"cross_upload_ms\":"<<mel_wait_ms
            <<",\"metal_encoder_copy_ms\":"<<encoder_copy_ms<<",\"host_queue_weightless_bytes_cap\":"<<host_queue_budget
            <<",\"decoder_starvation_ms\":"<<starvation_ms
            <<",\"decoder_starvation_events\":"<<starvation_events<<",\"overlap_command_wall_ms\":"<<gpu_overlap_ms
            <<",\"coreml_input_array_bytes\":"<<(coreml_loaded?c.ane_inflight*(size_t(AneEncoder::mel_bucket)*model.mels*sizeof(float)+sizeof(int32_t)):0)
            <<",\"coreml_output_arrays\":"<<ane_jobs
            <<",\"load_footprint_delta_bytes\":"<<coreml_load_footprint
            <<",\"predict_footprint_sample_peak_bytes\":"<<ane_footprint_peak
            <<",\"routing\":["<<ane_route_json<<"]}";
        json<<"\n}";
        out.publish(json.str());
        if (learned) profile_store->save(*learned);
        std::cerr<<index<<" chunks, "<<samples<<" samples, "<<milliseconds(start)/1000<<" s\n";
    }
}

void worker_reply(NSDictionary* fields) {
    NSData* bytes=[NSJSONSerialization dataWithJSONObject:fields options:0 error:nullptr];
    if (!bytes) throw std::runtime_error("cannot serialize worker response");
    std::cout.write(static_cast<const char*>(bytes.bytes),bytes.length)<<'\n'<<std::flush;
}

RunConfig worker_request(const RunConfig& defaults,NSDictionary* data) {
    static NSSet* fields=[NSSet setWithArray:@[@"id",@"input",@"output_dir",@"language",@"enc_batch",@"dec_batch",@"ane",@"chunker"]];
    for (NSString* key in data)
        if (![fields containsObject:key]) throw std::runtime_error("unknown worker field");
    auto string=[&](NSString* name) {
        NSString* value=data[name];
        if (![value isKindOfClass:NSString.class] || !value.length ||
            std::strlen(value.UTF8String)!=[value lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
            throw std::runtime_error(std::string("invalid worker field: ")+name.UTF8String);
        return std::string(value.UTF8String);
    };
    auto batch=[&](NSString* name) {
        NSNumber* value=data[name];
        if (![value isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)value)==CFBooleanGetTypeID() ||
            value.doubleValue<1 || value.doubleValue>1024 || value.doubleValue!=value.unsignedIntValue)
            throw std::runtime_error(std::string("invalid batch: ")+name.UTF8String);
        return value.unsignedIntValue;
    };
    RunConfig c=defaults;
    c.input=string(@"input");
    c.output=string(@"output_dir");
    if (data[@"language"]) c.language=string(@"language");
    if (data[@"chunker"]) {
        c.chunker=string(@"chunker");
        if (c.chunker!="legacy" && c.chunker!="s2")
            throw std::runtime_error("invalid worker chunker");
    }
    if (data[@"enc_batch"]) c.enc_batch=batch(@"enc_batch");
    if (data[@"dec_batch"]) c.dec_batch=batch(@"dec_batch");
    if (id enabled=data[@"ane"]) {
        if (CFGetTypeID((__bridge CFTypeRef)enabled)!=CFBooleanGetTypeID())
            throw std::runtime_error("ane must be a boolean");
        if (![enabled boolValue]) c.ane=AneMode::off;
        else if (c.ane==AneMode::off) throw std::runtime_error("start worker with an ANE mode first");
    }
    c.arguments.insert(c.arguments.end(),{"--input",c.input.string(),"--output-dir",c.output.string(),
        "--language",c.language,"--chunker",c.chunker,"--enc-batch",std::to_string(c.enc_batch)});
    if (c.dec_batch) c.arguments.insert(c.arguments.end(),{"--dec-batch",std::to_string(*c.dec_batch)});
    if (c.ane==AneMode::off) c.arguments.push_back("--no-ane");
    return c;
}
} // namespace

void transcribe(const RunConfig& c) {
    run_transcription(c,nullptr);
}

void transcription_worker(const RunConfig& defaults) {
    @autoreleasepool {
        const auto start=Clock::now();
        Session session(defaults);
        session.metal.emplace(defaults,session.model);
        // A pinned package is already prepared. Load it before advertising
        // readiness. Automatic export still waits for the first ANE job.
        if (defaults.ane==AneMode::adaptive && !defaults.ane_model_dir.empty() && !app_env("ANE_REPLAY_ROUTE")) {
            try {
                session.ane=std::make_unique<AneEncoder>(defaults.ane_model_dir,session.model_hash.value,
                                                         defaults.ane_inflight);
            } catch (const std::exception& e) {
                std::cerr<<"PaceTranscribe: Core ML preload failed, will retry on demand: "<<e.what()<<'\n';
            }
        }
        session.meter.load();
        worker_reply(@{@"status":@"ready",@"load_ms":@(milliseconds(start)),@"ane_loaded":@(session.ane!=nullptr)});
        for (std::string line;std::getline(std::cin,line);) @autoreleasepool {
            id identifier=NSNull.null;
            try {
                NSData* bytes=[NSData dataWithBytes:line.data() length:line.size()];
                id data=[NSJSONSerialization JSONObjectWithData:bytes options:0 error:nullptr];
                if (![data isKindOfClass:NSDictionary.class]) throw std::runtime_error("expected a JSON object");
                id value=data[@"id"];
                if (value && value!=NSNull.null && ![value isKindOfClass:NSString.class] &&
                    ![value isKindOfClass:NSNumber.class]) throw std::runtime_error("invalid request id");
                identifier=value ?: NSNull.null;
                const auto c=worker_request(defaults,data);
                run_transcription(c,&session);
                worker_reply(@{@"status":@"complete",@"id":identifier});
            } catch (const std::exception& e) {
                worker_reply(@{@"status":@"error",@"id":identifier,
                    @"error":[NSString stringWithUTF8String:e.what()] ?: @"transcription failed"});
            }
        }
    }
}
}
