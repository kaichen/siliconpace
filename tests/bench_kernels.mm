#include "metal/pipelines.hpp"
#include "bench/counters.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace flash;
namespace {
template<class T,auto Free> using Owner=std::unique_ptr<T,decltype(Free)>;
double median(std::array<double,3> samples) {
    std::ranges::sort(samples);
    return samples[1];
}
struct Result { double ms; double error; };

Result native(const Device& d,const Pipelines& p,Buffer w,const std::vector<float>& x,
              uint32_t m,uint32_t k,uint32_t n,WeightType type,
              const std::vector<double>& gold,const std::vector<size_t>& indices,bool fast_decode=false,bool wide=false) {
    auto input=d.shared(x.size()*sizeof(float)),out=d.shared(size_t(m)*n*sizeof(float)),nilbuf=d.shared(256);
    std::memcpy(input.contents(),x.data(),input.bytes);
    auto invoke=[&] {
        Commands cmd(d,p);
        dense(cmd,input,w,nilbuf,nilbuf,out,m,k,n,type,wide ? 8u : 0u,1,m<=32,0,fast_decode);
        return cmd.finish();
    };
    invoke();
    const double ms=median({invoke(),invoke(),invoke()});
    double error=0;
    const auto* actual=static_cast<const float*>(out.contents());
    for (size_t i=0;i<indices.size();++i) {
        if (!std::isfinite(actual[indices[i]])) throw std::runtime_error("nonfinite PaceTranscribe matrix output");
        error=std::max(error,std::abs(double(actual[indices[i]])-gold[i]));
    }
    return {ms,error};
}
Result half_path(const Device& d,const Pipelines& p,Buffer w,Buffer up,const std::vector<float>& x,
                 uint32_t m,uint32_t k,uint32_t n,WeightType type,std::string_view variant,
                 const std::vector<double>& gold,const std::vector<size_t>& indices) {
    auto input=d.shared(x.size()*sizeof(float)),out=d.shared(size_t(m)*n*sizeof(float)),nilbuf=d.shared(256);
    std::memcpy(input.contents(),x.data(),input.bytes);
    const bool gate=variant=="encoder_gate_half",down=variant=="encoder_down_half";
    auto packed=down ? d.shared(x.size()*sizeof(uint16_t)) : nilbuf;
    auto scales=down ? d.shared(size_t(m)*sizeof(float)) : nilbuf;
    Dispatch dims{};
    dims.rows=m;dims.in_width=k;dims.out_width=n;dims.weight_stride=row_bytes(type,k);
    const auto name=projection_name(std::string(variant)+"_",type);
    auto invoke=[&] {
        Commands cmd(d,p);
        if (gate)
            cmd.groups(name,{input,w,up,nilbuf,nilbuf,out},MTLSizeMake((n+31)/32,(m+63)/64,1),256,&dims,sizeof(dims));
        else if (down) {
            pack_swiglu(cmd,input,packed,scales,m,k);
            dense_scaled_swiglu(cmd,packed,scales,w,nilbuf,nilbuf,out,m,k,n,type,0,1);
        } else {
            const uint32_t rows=variant=="decode_small_half" ? 16u : 32u;
            cmd.groups(name,{input,w,nilbuf,nilbuf,out,nilbuf},MTLSizeMake((n+63)/64,(m+rows-1)/rows,1),
                       rows*4,&dims,sizeof(dims));
        }
        return cmd.finish();
    };
    invoke();
    const auto elapsed=median({invoke(),invoke(),invoke()});
    const auto* values=static_cast<const float*>(out.contents());
    double error=0;
    for (size_t i=0;i<indices.size();++i) {
        if (!std::isfinite(values[indices[i]])) throw std::runtime_error("nonfinite half-path matrix output");
        error=std::max(error,std::abs(double(values[indices[i]])-gold[i]));
    }
    return {elapsed,error};
}

Result reference(ggml_backend_t backend,Buffer w,const std::vector<float>& x,uint32_t m,uint32_t k,uint32_t n,
                 ggml_type type,bool fp32,const std::vector<double>& gold,const std::vector<size_t>& indices) {
    Owner<ggml_context,ggml_free> ctx(ggml_init({1<<20,nullptr,true}),ggml_free);
    auto* a=ggml_new_tensor_2d(ctx.get(),type,k,n);
    auto* b=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,k,m);
    auto* c=ggml_mul_mat(ctx.get(),a,b);
    if (fp32) ggml_prec_set_acc(c,GGML_PREC_F32);
    auto* graph=ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph,c);
    Owner<ggml_backend_buffer,ggml_backend_buffer_free> buffer(ggml_backend_alloc_ctx_tensors(ctx.get(),backend),
                                                              ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("ggml allocation failed");
    ggml_backend_tensor_set(a,w.contents(),0,w.bytes);
    ggml_backend_tensor_set(b,x.data(),0,x.size()*sizeof(float));
    auto invoke=[&] {
        const auto start=Clock::now();
        if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("ggml matrix failed");
        ggml_backend_synchronize(backend);
        return milliseconds(start);
    };
    invoke();
    const auto ms=median({invoke(),invoke(),invoke()});
    double error=0;
    for (size_t i=0;i<indices.size();++i) {
        float actual=0;
        ggml_backend_tensor_get(c,&actual,indices[i]*4,4);
        if (!std::isfinite(actual)) throw std::runtime_error("nonfinite ggml matrix output");
        error=std::max(error,std::abs(double(actual)-gold[i]));
    }
    return {ms,error};
}
void clock_probe(const Device& device,const Pipelines& pipes,const Gguf& model) {
    constexpr uint32_t rows=1752,in=1280,out=3840;
    const auto& tensor=model.tensor("enc.blk.0.ff1.gate.weight");
    if (tensor.type!=WeightType::q8_0 || tensor.shape[0]!=in || tensor.shape[1]!=out)
        throw std::runtime_error("clock probe requires the Full Q8_0 gate matrix");
    Weights weights(device,model);
    auto x=device.shared(size_t(rows)*in*sizeof(float));
    auto y=device.shared(size_t(rows)*out*sizeof(float));
    std::fill_n(static_cast<float*>(x.contents()),size_t(rows)*in,0.03125f);
    auto nilbuf=weights.null();
    Dispatch p{};
    p.rows=rows;p.in_width=in;p.out_width=out;p.weight_stride=row_bytes(tensor.type,in);
    constexpr uint32_t repetitions=4;
    auto run=[&] {
        Commands cmd(device,pipes);
        for (uint32_t i=0;i<repetitions;++i)
            cmd.groups("encoder_half_q8_0",{x,weights.bind(&tensor),nilbuf,nilbuf,y,nilbuf},
                       MTLSizeMake(out/64,(rows+31)/32,1),128,&p,sizeof(p));
        return cmd.finish()/repetitions;
    };
    run();
    const std::array samples{run(),run(),run()};
    const double ms=median(samples);
    std::cout<<"{\"gpu_ms_median\":"<<ms<<",\"gpu_ms_samples\":["<<samples[0]<<','<<samples[1]<<','<<samples[2]
             <<"],\"tflops\":"<<2.0*rows*in*out/(1e9*ms)
             <<",\"thermal_state\":"<<NSProcessInfo.processInfo.thermalState
             <<",\"dispatch_timestamp_sampling\":"
             <<([device.gpu supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary] ? "true" : "false")<<"}\n";
}

void gate_chain(const Device& device,const Pipelines& pipes,const std::filesystem::path& directory) {
    constexpr uint32_t rows=1752,width=1280,hidden=3840;
    constexpr std::array cases{
        std::pair{WeightType::q8_0,"cohere-transcribe-2-q8_0.gguf"},
        std::pair{WeightType::q4_0,"cohere-transcribe-2-q4_0.gguf"},
        std::pair{WeightType::q4_k,"cohere-transcribe-2-q4_k.gguf"},
        std::pair{WeightType::q3_k,"cohere-transcribe-2-q3_k_s.gguf"},
        std::pair{WeightType::f16,"cohere-transcribe-2-q8_0.gguf"}};
    std::cout<<"format,gate_tile,down,sample,gpu_ms,effective_tflops,max_delta_vs_control\n";
    for (const auto& [format,filename]:cases) @autoreleasepool {
        Gguf model(directory/filename);
        Weights weights(device,model);
        auto matrix=[&](const std::string& name,uint32_t k,uint32_t n) {
            const auto& tensor=model.tensor(name);
            const auto raw=weights.bind(&tensor);
            if (tensor.type==format) return raw;
            std::vector<float> unpacked(size_t(k)*n);
            ggml_get_type_traits(ggml_type(tensor.type))->to_float(raw.contents(),unpacked.data(),unpacked.size());
            auto result=device.shared(row_bytes(format,k)*n);
            if (ggml_quantize_chunk(ggml_type(format),unpacked.data(),result.contents(),0,n,k,nullptr)!=result.bytes)
                throw std::runtime_error("gate-chain quantization failed");
            return result;
        };
        struct Ffn {Buffer gate,up,down,gb,ub,db;};
        std::vector<Ffn> layers;
        for (const auto index:{0,12,24,44}) {
            const auto prefix="enc.blk."+std::to_string(index)+".ff1.";
            layers.push_back({matrix(prefix+"gate.weight",width,hidden),matrix(prefix+"up.weight",width,hidden),
                              matrix(prefix+"down.weight",hidden,width),weights.bind(&model.tensor(prefix+"gate.bias")),
                              weights.bind(&model.tensor(prefix+"up.bias")),weights.bind(&model.tensor(prefix+"down.bias"))});
        }
        const auto x=device.shared(size_t(rows)*width*4),out=device.shared(x.bytes);
        const auto product=device.shared(size_t(rows)*hidden*4),packed=device.shared(size_t(rows)*hidden*2);
        const auto maxima=device.shared(size_t(rows)*(hidden/32)*4),scales=device.shared(rows*4);
        for (size_t i=0;i<x.bytes/4;++i) static_cast<float*>(x.contents())[i]=float(int(i%127)-63)/32;
        auto run=[&](uint32_t tile,bool new_gate,bool new_down) {
            const auto gate=projection_name(new_gate ? tile==32 ? "enc_m1_gate32_" : "enc_m1_gate64_" : "enc_gate2_",format);
            const auto down=projection_name(new_down ? "enc_m1_down_" : "enc_down_",format);
            Dispatch g{},d{};
            g.rows=rows;g.in_width=width;g.out_width=hidden;g.weight_stride=row_bytes(format,width);g.flags=3;
            d.rows=rows;d.in_width=hidden;d.out_width=width;d.weight_stride=row_bytes(format,hidden);d.flags=3;d.scale=.5f;
            Commands cmd(device,pipes);
            for (const auto& layer:layers) {
                cmd.groups(gate,{x,layer.gate,layer.up,layer.gb,layer.ub,product,maxima},
                           MTLSizeMake(hidden/32,(rows+tile-1)/tile,1),tile*4,&g,sizeof(g));
                cmd.groups("enc_pack_down_input",{product,maxima,packed,scales},MTLSizeMake(rows,1,1),128,&d,sizeof(d));
                cmd.groups(down,{packed,layer.down,layer.db,x,out,scales},MTLSizeMake(width/64,(rows+31)/32,1),128,&d,sizeof(d));
            }
            return cmd.finish();
        };
        run(64,false,false);
        const auto* data=static_cast<const float*>(out.contents());
        const std::vector<float> control(data,data+out.bytes/4);
        for (uint32_t sample=0;sample<3;++sample) {
            for (uint32_t j=0;j<6;++j) {
                const uint32_t variant=sample==1 ? 5-j : j;
                const bool down=variant%2;
                const uint32_t tile=variant/2==1 ? 32 : 64;
                const double ms=run(tile,variant>=2,down);
                float maximum=0;
                for (size_t i=0;i<control.size();++i) {
                    if (!std::isfinite(data[i])) throw std::runtime_error("nonfinite gate-chain output");
                    maximum=std::max(maximum,std::abs(control[i]-data[i]));
                }
                std::cout<<type_name(format)<<','<<(variant<2 ? "control" : tile==32 ? "32" : "64")<<','
                         <<(down?"db":"control")<<','<<sample<<','<<ms<<','
                         <<6.0*rows*width*hidden*layers.size()/(1e9*ms)<<','<<maximum<<std::endl;
            }
        }
    }
}

void attention_roofline(const Device& device,const Pipelines& pipes) {
    constexpr uint32_t heads=8,width=160,stride=heads*width;
    const std::array lengths{427u,377u,430u,268u,413u,438u,421u,409u};
    std::cout<<"pack,rows,kernel,repetition,gpu_ms,tg_bytes,max_abs_delta\n";
    for (uint32_t count:{1u,4u,8u}) @autoreleasepool {
        std::vector<Seq> seqs;
        uint32_t rows=0;
        for (uint32_t i=0;i<count;++i) {seqs.push_back({rows,lengths[i]});rows+=lengths[i];}
        std::array<std::vector<TileRef>,2> offsets;
        for (uint32_t s=0;s<count;++s) for (uint32_t i=0;i<2;++i)
            for (uint32_t r=0;r<seqs[s].length;r+=8u<<i) offsets[i].push_back({s,r});
        const auto seq=device.shared(seqs.size()*sizeof(Seq));
        std::memcpy(seq.contents(),seqs.data(),seq.bytes);
        std::array<Buffer,2> tiles;
        for (size_t i=0;i<2;++i) {
            tiles[i]=device.shared(offsets[i].size()*sizeof(TileRef));
            std::memcpy(tiles[i].contents(),offsets[i].data(),tiles[i].bytes);
        }
        std::array<Buffer,7> buffers;
        std::minstd_rand random(7291);
        std::uniform_real_distribution<float> draw(-1,1);
        for (size_t j=0;j<buffers.size();++j) {
            buffers[j]=device.shared(size_t(rows)*stride*4);
            if (j<3) std::generate_n(static_cast<float*>(buffers[j].contents()),size_t(rows)*stride,[&]{return draw(random);});
        }
        Dispatch p{};p.heads=heads;p.head_dim=width;p.scale=1/std::sqrt(float(width));
        auto packed=device.shared(offsets[1].size()*heads*3*16*width*2);
        auto scales=device.shared(offsets[1].size()*heads*3*4);
        constexpr std::array names{"enc_attn_160","enc_attn_mma_160","enc_attn_mma_packed_160","enc_attn_mma_padded_160"};
        auto run=[&](size_t i) {
            Commands cmd(device,pipes);
            const size_t t=i?1:0;
            for (int loop=0;loop<8;++loop) {
                if (i>=2) {
                    cmd.groups("enc_attn_pack_160",{buffers[0],buffers[1],buffers[2],packed,scales,seq,tiles[t]},
                               MTLSizeMake(offsets[t].size(),heads,3),128,&p,sizeof(p));
                    cmd.groups(names[i],{packed,scales,buffers[i+3],seq,tiles[t]},
                               MTLSizeMake(offsets[t].size(),heads,1),128,&p,sizeof(p));
                } else cmd.groups(names[i],{buffers[0],buffers[1],buffers[2],buffers[i+3],seq,tiles[t]},
                                  MTLSizeMake(offsets[t].size(),heads,1),i?128:256,&p,sizeof(p));
            }
            return cmd.finish()/8;
        };
        for (size_t i=0;i<names.size();++i) run(i);
        const auto* a=static_cast<const float*>(buffers[3].contents());
        std::array<float,names.size()> deltas{};
        for (size_t j=1;j<names.size();++j) {
            const auto* b=static_cast<const float*>(buffers[j+3].contents());
            for (size_t i=0;i<size_t(rows)*stride;++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite attention output");
                deltas[j]=std::max(deltas[j],std::abs(a[i]-b[i]));
            }
        }
        for (size_t sample=0;sample<3*names.size();++sample) {
            const size_t i=sample/names.size()==1 ? names.size()-1-sample%names.size() : sample%names.size();
            std::cout<<count<<','<<rows<<','<<names[i]<<','<<sample<<','<<run(i)<<','
                     <<pipes.get(names[i]).staticThreadgroupMemoryLength<<','<<deltas[i]<<std::endl;
        }
    }
}

void decoder_attention_roofline(const Device& device,const Pipelines& pipes) {
    constexpr uint32_t heads=8,width=128,stride=heads*width;
    std::cout<<"active_rows,sequence_min,sequence_max,splits,sample,gpu_ms,max_abs_delta\n";
    for (uint32_t rows:{1u,4u,8u,16u,24u,32u}) @autoreleasepool {
        const auto q=device.shared(size_t(rows)*stride*4),state=device.shared(size_t(rows)*sizeof(DecodeState));
        const auto selection=device.shared(rows*4),slots=device.shared(size_t(rows)*sizeof(CacheSlot));
        auto* cache=static_cast<CacheSlot*>(slots.contents());
        auto* active=static_cast<uint32_t*>(selection.contents());
        auto* states=static_cast<DecodeState*>(state.contents());
        size_t bytes=0;
        for (uint32_t i=0;i<rows;++i) {
            const uint32_t frames=438-i%17*3;
            const uint64_t span=size_t(frames)*stride*4;
            cache[i]={0,0,bytes,bytes+span,frames,0};
            active[i]=i;states[i]={0,0,0,0,0,32,7,6};
            bytes+=2*span;
        }
        const auto kv=device.shared(bytes),partial=device.shared(size_t(rows)*heads*4*FullCrossPartialFloats*sizeof(float));
        const auto output=device.shared(q.bytes),oracle=device.shared(q.bytes),q_gamma=device.shared(width*4);
        for (size_t i=0;i<q.bytes/4;++i) static_cast<float*>(q.contents())[i]=float(int(i%19)-9)/32;
        for (size_t i=0;i<kv.bytes/4;++i) static_cast<float*>(kv.contents())[i]=float(int(i%53)-26)/32;
        std::fill_n(static_cast<float*>(q_gamma.contents()),width,1.0f);
        Dispatch p{};p.heads=heads;p.kv_heads=heads;p.head_dim=width;p.origin=1;p.scale=1/std::sqrt(float(width));
        auto run=[&](uint32_t splits,bool exact,Buffer out) {
            Commands cmd(device,pipes);
            const auto grid=MTLSizeMake(heads,rows,1);
            for (int step=0;step<16;++step) {
                if (splits==1) cmd.groups("decode_cross",{q,kv,slots,state,out,selection,q_gamma},grid,128,&p,sizeof(p));
                else {
                    p.extent=splits;
                    cmd.groups(exact?"decode_cross_partial_exact":"decode_cross_partial",
                               {q,kv,slots,state,selection,partial},MTLSizeMake(heads,rows,splits),
                               128/splits,&p,sizeof(p));
                    p.extent=exact?4:splits;
                    cmd.groups("decode_cross_merge",{partial,out},grid,32,&p,sizeof(p));
                }
            }
            return cmd.finish()/16;
        };
        run(1,false,oracle);
        run(2,false,output);
        run(4,false,output);
        run(2,true,output);
        for (uint32_t sample=0;sample<3;++sample) {
            for (uint32_t j=0;j<4;++j) {
                const uint32_t route=sample==1 ? 3-j : j;
                const bool exact=route==3;
                const uint32_t splits=exact?2:1u<<route;
                const double ms=run(splits,exact,output);
                float error=0;
                for (size_t i=0;i<q.bytes/4;++i) {
                    const auto a=static_cast<const float*>(oracle.contents())[i],b=static_cast<const float*>(output.contents())[i];
                    if (!std::isfinite(b)) throw std::runtime_error("nonfinite split-K result");
                    error=std::max(error,std::abs(a-b));
                }
                std::cout<<rows<<','<<438-3*std::min(rows-1,16u)<<",438,"<<splits<<(exact?"-exact":"")
                         <<','<<sample<<','<<ms<<','<<error<<std::endl;
            }
        }
    }
}
void cross_rms_bench(const Device& device,const Pipelines& pipes) {
    constexpr uint32_t heads=8,width=128,stride=heads*width;
    std::cout<<"rows,kv_type,variant,sample,gpu_ms\n";
    for (uint32_t rows:{1u,4u,8u,16u,24u,32u}) @autoreleasepool {
        const auto q=device.shared(size_t(rows)*stride*4),q_normed=device.shared(q.bytes);
        const auto state=device.shared(size_t(rows)*sizeof(DecodeState));
        const auto selection=device.shared(rows*4),slots=device.shared(size_t(rows)*sizeof(CacheSlot));
        const auto half_slots=device.shared(size_t(rows)*sizeof(CacheSlot));
        auto* cache=static_cast<CacheSlot*>(slots.contents());
        auto* hcache=static_cast<CacheSlot*>(half_slots.contents());
        auto* active=static_cast<uint32_t*>(selection.contents());
        auto* states=static_cast<DecodeState*>(state.contents());
        size_t bytes=0;
        for (uint32_t i=0;i<rows;++i) {
            const uint32_t frames=438-i%17*3;
            const uint64_t span=size_t(frames)*stride*4;
            cache[i]={0,0,bytes,bytes+span,frames,0};
            hcache[i]={0,0,bytes/2,(bytes+span)/2,frames,0};
            active[i]=i;states[i]={0,0,0,0,0,32,7,6};
            bytes+=2*span;
        }
        const auto kv=device.shared(bytes),kv16=device.shared(bytes/2);
        const auto q_gamma=device.shared(width*4);
        const auto out_unfused=device.shared(q.bytes),out_fused=device.shared(q.bytes);
        for (size_t i=0;i<q.bytes/4;++i) static_cast<float*>(q.contents())[i]=float(int(i%19)-9)/32;
        for (size_t i=0;i<kv.bytes/4;++i) {
            const float v=float(int(i%53)-26)/32;
            static_cast<float*>(kv.contents())[i]=v;
            static_cast<_Float16*>(kv16.contents())[i]=_Float16(v);
        }
        for (uint32_t i=0;i<width;++i)
            static_cast<float*>(q_gamma.contents())[i]=(i&1 ? -1.0f : 1.0f)*(0.45f+0.013f*float(i));
        Dispatch p{};
        p.heads=heads;p.kv_heads=heads;p.head_dim=width;p.origin=1;
        p.scale=1/std::sqrt(float(width));p.epsilon=1e-5f;
        const auto grid=MTLSizeMake(heads,rows,1);
        auto run_pair=[&](bool f16,bool fused) {
            Commands cmd(device,pipes);
            const char* kernel=f16 ? "decode_cross_fused_f16" : "decode_cross_fused";
            Buffer mem=f16 ? kv16 : kv,map=f16 ? half_slots : slots;
            Buffer out=fused ? out_fused : out_unfused;
            for (int step=0;step<16;++step) {
                if (fused) {
                    p.flags=1;
                    cmd.groups(kernel,{q,mem,map,state,selection,out,q_gamma},grid,128,&p,sizeof(p));
                } else {
                    rms(cmd,q,q_gamma,q_normed,rows*heads,width,p.epsilon);
                    p.flags=0;
                    cmd.groups(kernel,{q_normed,mem,map,state,selection,out,q_gamma},grid,128,&p,sizeof(p));
                }
            }
            return cmd.finish()/16;
        };
        for (bool f16:{false,true}) {
            run_pair(f16,false);
            run_pair(f16,true);
            if (std::memcmp(out_unfused.contents(),out_fused.contents(),q.bytes)!=0)
                throw std::runtime_error("cross-rms fused output mismatch");
            const char* kv_name=f16 ? "f16" : "f32";
            for (uint32_t sample=0;sample<3;++sample) {
                const bool first_fused=(sample%2)==1;
                for (int k=0;k<2;++k) {
                    const bool fused=(k==0) ? first_fused : !first_fused;
                    const double ms=run_pair(f16,fused);
                    std::cout<<rows<<','<<kv_name<<','<<(fused ? "fused" : "unfused")<<','<<sample<<','<<ms<<std::endl;
                }
            }
        }
    }
}
void roofline(const Device& device,const Pipelines& pipes,ggml_backend_t backend,const std::filesystem::path& directory) {
    constexpr uint32_t m=1752;
    constexpr std::array layers{0,12,24,44};
    constexpr std::array cases{
        std::pair{WeightType::q8_0,"cohere-transcribe-2-q8_0.gguf"},
        std::pair{WeightType::q4_0,"cohere-transcribe-2-q4_0.gguf"},
        std::pair{WeightType::q4_k,"cohere-transcribe-2-q4_k.gguf"},
        std::pair{WeightType::q3_k,"cohere-transcribe-2-q3_k_s.gguf"},
        std::pair{WeightType::f16,"cohere-transcribe-2-q8_0.gguf"}};
    struct Shape {std::string_view name,weight;uint32_t k,n;};
    constexpr Shape shapes[]{{"gate","ff1.gate",1280,3840},{"down","ff1.down",3840,1280},
        {"attention","attn.q",1280,1280},{"conv","conv.pw1",1280,2560}};
    struct Kernel {const char* prefix;uint32_t rows;};
    constexpr Kernel kernels[]{{"enc_mm_",32},{"enc_m1_s32_",32},{"enc_m1_s40_",32},
        {"enc_m1_db_",32},{"enc_m1_r64_",64},{"enc_m1_direct_",32}};
    std::cout<<"family,M,K,N,format,epilogue,engine,layers,sample,gpu_ms,wall_ms,tflops,logical_weight_GBs,max_sample_abs_error,tg_bytes\n";
    for (const auto& [format,filename]:cases) @autoreleasepool {
        Gguf model(directory/filename);
        Weights weights(device,model);
        const auto type=static_cast<ggml_type>(format);
        for (const auto [family,weight,k,n]:shapes) @autoreleasepool {
            auto x=device.shared(size_t(m)*k*4), y=device.shared(size_t(m)*n*4);
            auto bias=device.shared(n*4),residual=device.shared(y.bytes);
            auto input=static_cast<float*>(x.contents());
            for (size_t i=0;i<size_t(m)*k;++i) input[i]=float(int(i%23)-11)*0x1p-5f;
            std::fill_n(static_cast<float*>(bias.contents()),n,0.03125f);
            std::fill_n(static_cast<float*>(residual.contents()),size_t(m)*n,0.0625f);
            std::array<Buffer,layers.size()> matrices;
            for (size_t i=0;i<layers.size();++i) {
                const std::string name="enc.blk."+std::to_string(layers[i])+"."+std::string(weight)+".weight";
                const auto& tensor=model.tensor(name);
                const auto raw=weights.bind(&tensor);
                if (tensor.type==format) matrices[i]=raw;
                else {
                    std::vector<float> source(size_t(k)*n);
                    ggml_get_type_traits(ggml_type(tensor.type))->to_float(raw.contents(),source.data(),int64_t(source.size()));
                    auto target=device.shared(row_bytes(format,k)*n);
                    if (ggml_quantize_chunk(type,source.data(),target.contents(),0,n,k,nullptr)!=target.bytes)
                        throw std::runtime_error("roofline quantization size mismatch");
                    matrices[i]=target;
                }
            }
            for (uint32_t flags:{0u,3u}) @autoreleasepool {
                Owner<ggml_context,ggml_free> ctx(ggml_init({1<<20,nullptr,true}),ggml_free);
                auto* a=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,k,m);
                auto* b=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,n);
                auto* add=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,m);
                auto* graph=ggml_new_graph(ctx.get());
                std::array<ggml_tensor*,layers.size()> w{};
                ggml_tensor* result=nullptr;
                for (size_t l=0;l<layers.size();++l) {
                    w[l]=ggml_new_tensor_2d(ctx.get(),type,k,n);
                    result=ggml_mul_mat(ctx.get(),w[l],a);
                    if (flags) result=ggml_add(ctx.get(),add,ggml_scale(ctx.get(),ggml_add(ctx.get(),result,b),0.5f));
                    ggml_build_forward_expand(graph,result);
                }
                Owner<ggml_backend_buffer,ggml_backend_buffer_free> storage(ggml_backend_alloc_ctx_tensors(ctx.get(),backend),ggml_backend_buffer_free);
                if (!storage) throw std::runtime_error("ggml roofline allocation failed");
                ggml_backend_tensor_set(a,x.contents(),0,x.bytes);
                ggml_backend_tensor_set(b,bias.contents(),0,bias.bytes);
                ggml_backend_tensor_set(add,residual.contents(),0,residual.bytes);
                for (size_t l=0;l<layers.size();++l)
                    ggml_backend_tensor_set(w[l],matrices[l].contents(),0,matrices[l].bytes);
                Dispatch p{};
                p.in_width=k;p.out_width=n;p.rows=m;p.flags=flags;p.weight_stride=row_bytes(format,k);p.scale=.5f;
                auto native_run=[&](const std::string& name,uint32_t tile) {
                    const auto start=Clock::now();
                    Commands cmd(device,pipes);
                    for (const auto weight:matrices)
                        cmd.groups(name,{x,weight,bias,residual,y,bias},MTLSizeMake(n/64,(m+tile-1)/tile,1),tile*4,&p,sizeof(p));
                    const double ms=cmd.finish();
                    return std::pair{ms,milliseconds(start)};
                };
                auto reference_run=[&] {
                    const auto start=Clock::now();
                    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
                        throw std::runtime_error("ggml roofline graph failed");
                    ggml_backend_synchronize(backend);
                    return milliseconds(start);
                };
                reference_run();
                std::vector<float> row(k);
                auto error=[&](bool ggml) {
                    double maximum=0;
                    for (uint32_t j=0;j<32;++j) {
                        const uint32_t r=j*17%m,c=j*437%n;
                        const auto* ptr=static_cast<const std::byte*>(matrices.back().contents())+c*p.weight_stride;
                        ggml_get_type_traits(type)->to_float(ptr,row.data(),k);
                        double gold=0;
                        for (uint32_t i=0;i<k;++i) gold+=double(input[size_t(r)*k+i])*row[i];
                        if (flags) gold=0.0625+0.5*(gold+0.03125);
                        const auto at=size_t(r)*n+c;
                        float actual;
                        if (ggml) ggml_backend_tensor_get(result,&actual,at*4,4);
                        else actual=static_cast<float*>(y.contents())[at];
                        if (!std::isfinite(actual)) throw std::runtime_error("nonfinite roofline output");
                        maximum=std::max(maximum,std::abs(gold-actual));
                    }
                    return maximum;
                };
                const double ggml_error=error(true);
                std::array<double,std::size(kernels)> native_error{};
                auto publish=[&](std::string_view name,int sample,double gpu,double wall,double abs_error,size_t scratch) {
                    const double ms=gpu ? gpu : wall;
                    std::cout<<family<<','<<m<<','<<k<<','<<n<<','<<type_name(format)<<','<<flags<<','
                             <<name<<','<<layers.size()<<','<<sample<<',';
                    if (gpu) std::cout<<gpu;
                    std::cout<<','<<wall<<','<<2.0*m*k*n*layers.size()/(1e9*ms)<<','
                             <<matrices[0].bytes*layers.size()/(1e6*ms)<<','<<abs_error<<','<<scratch<<std::endl;
                };
                for (int sample=0;sample<3;++sample) {
                    if (sample!=1) publish("ggml_sync_default",sample,0,reference_run(),ggml_error,0);
                    for (size_t j=0;j<std::size(kernels);++j) {
                        const size_t i=sample==1 ? std::size(kernels)-1-j : j;
                        const auto [prefix,tile]=kernels[i];
                        if (i+1==std::size(kernels) && format!=WeightType::f16) continue;
                        const auto name=projection_name(prefix,format);
                        if (!sample) {native_run(name,tile);native_error[i]=error(false);}
                        const auto [gpu,wall]=native_run(name,tile);
                        publish(name,sample,gpu,wall,native_error[i],pipes.get(name).staticThreadgroupMemoryLength);
                    }
                    if (sample==1) publish("ggml_sync_default",sample,0,reference_run(),ggml_error,0);
                }
            }
        }
    }
}
}
int main(int argc,char** argv) {
    if (argc<2 || argc>3) {
        std::cerr<<"bench_kernels Q8_GGUF [--quick|--half-gate|--clock-probe|--roofline|--gate-chain"
                   "|--attention|--decoder-attention|--cross-rms|--few-row]\n";
        return 2;
    }
    const bool quick=argc==3 && std::string_view(argv[2])=="--quick";
    const bool half_gate=argc==3 && std::string_view(argv[2])=="--half-gate";
    const bool clock=argc==3 && std::string_view(argv[2])=="--clock-probe";
    const bool sustained=argc==3 && std::string_view(argv[2])=="--roofline";
    const bool chain=argc==3 && std::string_view(argv[2])=="--gate-chain";
    const bool attention=argc==3 && std::string_view(argv[2])=="--attention";
    const bool decoder_attention=argc==3 && std::string_view(argv[2])=="--decoder-attention";
    const bool cross_rms=argc==3 && std::string_view(argv[2])=="--cross-rms";
    const bool few_row=argc==3 && std::string_view(argv[2])=="--few-row";
    if (argc==3 && !quick && !half_gate && !clock && !sustained && !chain && !attention && !decoder_attention && !cross_rms && !few_row) return 2;
    @autoreleasepool {
        Device d;
        Pipelines pipes(d,{});
        if (chain) {gate_chain(d,pipes,std::filesystem::path(argv[1]).parent_path());return 0;}
        if (attention) {attention_roofline(d,pipes);return 0;}
        if (decoder_attention) {decoder_attention_roofline(d,pipes);return 0;}
        if (cross_rms) {cross_rms_bench(d,pipes);return 0;}
        Gguf model(argv[1]);
        if (clock) {clock_probe(d,pipes,model);return 0;}
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev || std::string_view(ggml_backend_dev_name(dev)).find("MTL")==std::string_view::npos)
            throw std::runtime_error("pinned ggml Metal device unavailable");
        Owner<ggml_backend,ggml_backend_free> backend(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
        if (!backend) throw std::runtime_error("cannot initialize ggml Metal");
        if (sustained) {roofline(d,pipes,backend.get(),std::filesystem::path(argv[1]).parent_path());return 0;}
        const auto names=few_row ? std::array{"dec.blk.0.attn_q.weight","dec.blk.0.ffn_gate.weight","dec.blk.0.ffn_down.weight","dec.emb.weight"} :
            std::array{"enc.blk.0.ff1.gate.weight","enc.blk.0.ff1.down.weight","dec.blk.0.ffn_gate.weight","dec.emb.weight"};
        const std::array formats{WeightType::q8_0,WeightType::q4_0,WeightType::q4_k,WeightType::q3_k,WeightType::f16};
        const std::array decode_rows{1u,2u,4u,8u,16u,24u,32u,438u,1752u,3504u};
        std::mt19937 rng(20261208);
        std::uniform_real_distribution<float> normal(-0.5f,0.5f);
        std::cout<<"tensor,M,K,N,format,engine,median_ms,tflops,logical_weight_GBs,max_sample_abs_error,checked_outputs\n";
        for (auto name:names) {
            const std::string_view tensor_name=name;
            const bool gate=tensor_name=="enc.blk.0.ff1.gate.weight";
            const bool down=tensor_name=="enc.blk.0.ff1.down.weight";
            const auto& tensor=model.tensor(name);
            const auto k=uint32_t(tensor.shape[0]),n=uint32_t(tensor.shape[1]);
            std::vector<float> canonical(size_t(k)*n);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(model.mapping()->data()+tensor.offset,canonical.data(),int64_t(k)*n);
            for (auto format:formats) {
                if (quick && format!=WeightType::q8_0) continue;
                const auto type=static_cast<ggml_type>(format);
                const auto stride=row_bytes(format,k);
                Buffer weight=d.shared(stride*n);
                if (format==WeightType::q8_0) std::memcpy(weight.contents(),model.mapping()->data()+tensor.offset,weight.bytes);
                else if (ggml_quantize_chunk(type,canonical.data(),weight.contents(),0,n,k,nullptr)!=weight.bytes)
                    throw std::runtime_error("ggml packed size mismatch");
                Buffer up;
                if (gate && half_gate) {
                    const auto& tensor_up=model.tensor("enc.blk.0.ff1.up.weight");
                    const auto* source=model.mapping()->data()+tensor_up.offset;
                    up=d.shared(stride*n);
                    if (format==WeightType::q8_0) std::memcpy(up.contents(),source,up.bytes);
                    else {
                        std::vector<float> up_dense(size_t(k)*n);
                        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(source,up_dense.data(),int64_t(k)*n);
                        if (ggml_quantize_chunk(type,up_dense.data(),up.contents(),0,n,k,nullptr)!=up.bytes)
                            throw std::runtime_error("ggml up tensor size mismatch");
                    }
                }
                for (const auto m:decode_rows) @autoreleasepool {
                    if (quick && m!=1 && m!=8 && m!=438) continue;
                    if (few_row && m>32) continue;
                    if (half_gate && m!=((gate||down) ? 1752u : 16u)) continue;
                    std::vector<float> input(size_t(m)*k);
                    for (auto& value:input) value=normal(rng);
                    std::vector<size_t> indices;
                    std::vector<double> gold,gate_gold;
                    std::vector<float> dense_row(k);
                    for (uint32_t j=0;j<256;++j) {
                        const uint32_t row=uint32_t((uint64_t(j)*17+1)%m);
                        const uint32_t col=(j*437+n-1)%n;
                        const auto* packed=static_cast<const std::byte*>(weight.contents())+size_t(col)*stride;
                        ggml_get_type_traits(type)->to_float(packed,dense_row.data(),k);
                        double reference=0;
                        for (uint32_t x=0;x<k;++x) reference+=double(dense_row[x])*input[size_t(row)*k+x];
                        indices.push_back(size_t(row)*n+col);
                        gold.push_back(reference);
                        if (up.object) {
                            const auto* packed_up=static_cast<const std::byte*>(up.contents())+size_t(col)*stride;
                            ggml_get_type_traits(type)->to_float(packed_up,dense_row.data(),k);
                            double other=0;
                            for (uint32_t x=0;x<k;++x) other+=double(dense_row[x])*input[size_t(row)*k+x];
                            gate_gold.push_back(reference*other/(1+std::exp(-reference)));
                        }
                    }
                    auto print=[&](const char* name_engine,Result r,double matrices=1) {
                        std::cout<<name<<','<<m<<','<<k<<','<<n<<','<<type_name(format)<<','<<name_engine<<','
                                 <<r.ms<<','<<matrices*2.0*m*k*n/(1e9*r.ms)<<','<<matrices*weight.bytes/(1e6*r.ms)<<','
                                 <<r.error<<','<<indices.size()<<std::endl;
                    };
                    const bool wide=tensor_name=="dec.blk.0.ffn_down.weight";
                    print("pacetranscribe_gpu",native(d,pipes,weight,input,m,k,n,format,gold,indices));
                    if (few_row) print("pacetranscribe_decode_specialized",native(d,pipes,weight,input,m,k,n,format,gold,indices,true,wide));
                    print("ggml_sync_default",reference(backend.get(),weight,input,m,k,n,type,false,gold,indices));
                    print("ggml_sync_f32",reference(backend.get(),weight,input,m,k,n,type,true,gold,indices));
                    if (half_gate) {
                        const char* variant=gate ? "encoder_half" : (down ? "encoder_down_half" : "decode_small_half");
                        print(variant,half_path(d,pipes,weight,{},input,m,k,n,format,variant,gold,indices));
                        if (up.object)
                            print("encoder_gate_half",half_path(d,pipes,weight,up,input,m,k,n,format,
                                                               "encoder_gate_half",gate_gold,indices),2);
                    }
                }
            }
        }
    }
}
