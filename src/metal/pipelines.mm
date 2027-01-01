#include "app_paths.hpp"
#include "pipelines.hpp"
#include "bench/counters.hpp"
#include "shaders.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

namespace flash {
namespace {
std::string explanation(NSError* err) {
    const char* text=err.localizedDescription.UTF8String;
    return text ? text : "unknown Metal error";
}
std::string_view experiment(const char* name) {
    const auto* value=app_env(name);
    return value ? value : "";
}
std::string_view projection_layout() {
    static const auto value=experiment("FULL_PROJECTION");
    return value;
}
std::string_view projection_variant() {
    const auto layout=projection_layout();
    if (layout=="s32") return "enc_m1_s32_";
    if (layout=="s40") return "enc_m1_s40_";
    if (layout=="db") return "enc_m1_db_";
    if (layout=="r64") return "enc_m1_r64_";
    return "enc_mm_";
}
std::string_view gate_variant() {
    static const auto variant=experiment("FULL_GATE");
    if (variant=="32") return "enc_m1_gate32_";
    if (variant=="64") return "enc_m1_gate64_";
    return "enc_gate2_";
}
std::string_view down_variant() {
    static const auto variant=experiment("FULL_DOWN");
    return variant=="db" ? "enc_m1_down_" : "enc_down_";
}
#define ENCODER_NAMES(F) "encoder32_" #F, "encoder64_" #F, "encoder_half_" #F, "encoder_gate32_" #F, "encoder_gate64_" #F, \
    "encoder_gate_half_" #F, "encoder_down_half_" #F, "decode_small_half_" #F, \
    "enc_mm_" #F, "enc_gate2_" #F, "enc_down_" #F, "dec_mma_" #F, "dec_mma8_" #F, "dec_gate2_" #F, \
    "enc_m1_s32_" #F, "enc_m1_s40_" #F, "enc_m1_db_" #F, "enc_m1_r64_" #F, "enc_m1_down_" #F, \
    "enc_m1_gate32_" #F, "enc_m1_gate64_" #F
#define DECODE_NAMES(F) "decode_gemv_" #F, "decode_small_m_" #F, "head_tile_" #F, "decode_qkv_" #F, "decode_gate_up_" #F, \
    "head_tile_max_" #F, "head_tile_mma_" #F, "head_tile_mma8_" #F
#define LOW_NAMES(F) "low_qkv_" #F, "low_cross_" #F, "low_dense_" #F, "low_gate_" #F, "low_head_" #F
constexpr std::string_view functions[]={LOW_NAMES(q8_0),LOW_NAMES(q4_0),LOW_NAMES(q3_k),LOW_NAMES(q4_k),
    "gemm_f32","gemm_f16","gemm_q8_0","gemm_q4_0","gemm_q4_k","gemm_q3_k","gemm_q5_k","gemm_q6_k","gemv","gemv_batch",
    "enc_m1_direct_f16","enc_rms_packed","enc_gate_packed_q8_0",
    "dec_mma8_direct_q8_0","dec_mma8_direct_q4_0","probe_simd_lane_map",
    "gate_up_swiglu","rms_rows","qk_norm_rope","sub_conv3_s2","sub_dw3_s2","sub_pw1_silu","sub_s2_strip",
    "conv_glu_dw_silu","flash_enc","flash_cross","flash_self_gqa","cross_pack",
    "embed_rows","kv_append","lm_head_partial","argmax_advance","slot_init",
    "decode_cross_128","decode_qk_rope_append","decode_self_gqa","decode_cross_fused","decode_cross","decode_self_pair","decode_cross_partial","decode_cross_partial_exact","decode_cross_merge",
    "decode_cross_f16","decode_cross_fused_f16",
    "head_reduce_advance","head_finish","embed_slots","gather_prompt_tail","cross_scatter",
    "conv_glu_tile","flash_enc_tile","decode_down8_q8_0","decode_down2_q8_0","decode_down64_q8_0","scale_swiglu_rows","enc_pack_down_input",
    "enc_qk_rms_rope","enc_conv9","enc_attn_160","enc_attn_mma_160","enc_attn_mma_packed_160","enc_attn_mma_direct_160","enc_attn_mma_padded_160","enc_attn_pack_160",
    "enc_attn_96","enc_attn_96_half","enc_attn_pack_96","enc_attn_mma_packed_96",
    "enc_rope_panel","enc_store_half","enc_copy_rows","enc_conv_panel",
    "cross_pack_kv_q8","cross_pack_kv_q4","dec_rope_page_f16","dec_rope_page_q8",
    "dec_attn_self_f16","dec_attn_self_q8","dec_attn_cross_q8","dec_attn_cross_q4","dec_mv_q4_k",
    ENCODER_NAMES(q5_k),ENCODER_NAMES(q6_k),DECODE_NAMES(q5_k),DECODE_NAMES(q6_k),
    ENCODER_NAMES(f32),ENCODER_NAMES(f16),ENCODER_NAMES(q4_0),ENCODER_NAMES(q8_0),ENCODER_NAMES(q4_k),ENCODER_NAMES(q3_k),
    DECODE_NAMES(f32),DECODE_NAMES(f16),DECODE_NAMES(q4_0),DECODE_NAMES(q8_0),DECODE_NAMES(q4_k),DECODE_NAMES(q3_k)};
#undef LOW_NAMES
#undef DECODE_NAMES
#undef ENCODER_NAMES
}
bool full_mma_attention(bool production) {
    static const auto route=experiment("FULL_ATTN");
    return route=="mma" || full_packed_attention(production);
}
bool full_packed_attention(bool production) {
    static const auto route=experiment("FULL_ATTN");
    return route=="packed" || route=="direct" || (route.empty() && production);
}
namespace {
bool direct_flag(const char* specific,bool dynamic_caching) {
    const auto v=experiment(specific);
    if (v=="1" || v=="on") return true;
    if (v=="0" || v=="off") return false;
    const auto all=experiment("APPLE9_DIRECT");
    if (all=="1" || all=="on") return true;
    if (all=="0" || all=="off") return false;
    return dynamic_caching;
}
}
bool direct_attention_enabled(bool dynamic_caching) {
    if (experiment("FULL_ATTN")=="direct") return true;
    if (experiment("FULL_ATTN")=="packed") return false;
    return direct_flag("DIRECT_ATTN",dynamic_caching);
}
bool direct_dec8_enabled() {
    return direct_flag("DIRECT_DEC8",true);
}
uint32_t full_cross_splits(bool production) {
    static const auto value=experiment("FULL_CROSS_SPLIT");
    return value=="4" ? 4 : value=="2" || value=="exact2" || (value.empty() && production) ? 2 : 1;
}
bool full_cross_exact() {
    static const bool exact=experiment("FULL_CROSS_SPLIT")=="exact2";
    return exact;
}
bool full_paired_self(bool production) {
    static const auto route=experiment("FULL_SELF");
    return route=="paired" || (route.empty() && production);
}
Pipelines::Pipelines(const Device& device,std::filesystem::path cache,const Cohere* model,uint32_t nano_slots,
                     bool diagnostic_logits,bool throughput,AnePacing* pacing)
    : full_model_(model && model->d==1280 && model->head==160),
      dynamic_caching_(device.dynamic_caching()),pacing_(pacing) {
    if (full_model_) {
        const auto type=model->encoder.front().ff1.gate.tensor->type;
        full_production_=throughput && (type==WeightType::q8_0 || type==WeightType::q4_0 || type==WeightType::q3_k);
        const auto route=experiment("FULL_DECODE");
        if (route=="mma-split" || (route.empty() && full_production_ && type==WeightType::q8_0))
            full_decode_=FullDecodeRoute::split;
        else if (route=="mma-head8" || (route.empty() && full_production_ && type==WeightType::q3_k))
            full_decode_=FullDecodeRoute::head8;
        else if (route.empty() && throughput && !diagnostic_logits &&
                 (type==WeightType::q4_0 || type==WeightType::q4_k)) full_decode_=FullDecodeRoute::split;
        else if (route=="mma") full_decode_=FullDecodeRoute::mma;
        else if (route=="mma-tail") full_decode_=FullDecodeRoute::tail;
        // Reserve the 64-row down kernel for the default Full Q8 route.
        default_q8_decode_=full_production_ && type==WeightType::q8_0 && !diagnostic_logits &&
            full_decode_==FullDecodeRoute::split && route.empty() && experiment("FULL_CROSS_SPLIT").empty() &&
            model->a==128 && model->q_heads==2*model->kv_heads &&
            model->decoder.front().ff.down.tensor->type==WeightType::q8_0;
    }
    @autoreleasepool {
    if (cache.empty()) cache=app_cache(NSHomeDirectory().UTF8String);
    std::error_code ec;
    std::filesystem::create_directories(cache,ec);
    const auto version=NSProcessInfo.processInfo.operatingSystemVersion;
    NSString* os=NSProcessInfo.processInfo.operatingSystemVersionString;
    // The OS build identifies the runtime shader compiler. Shader hash includes ABI and all functions.
    std::string key=std::string(shader_revision)+"-"+std::to_string(device.gpu.registryID)+"-"+
        std::to_string(version.majorVersion)+"."+std::to_string(version.minorVersion)+"."+std::to_string(version.patchVersion);
    // Opening an archive scans even unused functions. Keep other model
    // families and the all-kernel diagnostics out of the hot launch path.
    if (model) key+="-"+std::to_string(model->d)+"-"+type_name(model->encoder.front().ff1.gate.tensor->type);
    std::string build=os.UTF8String;
    for (auto& c:build) if (!std::isalnum(static_cast<unsigned char>(c))) c='_';

    NSError* error=nil;
    id<MTLLibrary> library=nil;
    if constexpr (sizeof(shader_library)>1) {
        auto data=dispatch_data_create(shader_library,sizeof(shader_library)-1,nullptr,^{});
        library=[device.gpu newLibraryWithData:data error:&error];
    }
    precompiled_=library!=nil;
    const auto path=cache/(key+"-"+build+(precompiled_ ? "-metal31-safe-precise.metalarc" : "-precise.metalarc"));
    NSURL* url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    std::array<bool,size_t(WeightType::q6_k)+1> active_types{};
    if (model) for (const auto& [name,tensor]:model->gguf.tensors())
        if (!name.starts_with("ctc.") && !name.starts_with("ts.") && !name.starts_with("wb.")) active_types[size_t(tensor.type)]=true;
    nano_throughput_=model && throughput && !nano_slots && !diagnostic_logits && model->d==768 && model->head==96;
    // K-quant Nano changes greedy tokens with half MMA projections on long batches.
    nano_mma_=nano_throughput_ && model->emb.tensor->type==WeightType::q8_0 &&
        model->encoder.front().ff1.gate.tensor->type==WeightType::q8_0;
    low_decode_=model && throughput && !nano_slots && !diagnostic_logits && model->e==1024 && model->a==128 &&
        model->q_heads==2*model->kv_heads && model->u%128==0;
    if (!library) {
        MTLCompileOptions* options=[MTLCompileOptions new];
        options.languageVersion=MTLLanguageVersion3_1;
        options.mathMode=MTLMathModeSafe;
        options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        // Exclude unused specializations before source compilation as well as PSO creation.
        NSMutableDictionary* macros=[NSMutableDictionary dictionary];
        if (!model || active_types[size_t(WeightType::q5_k)] || active_types[size_t(WeightType::q6_k)]) macros[@"MIXED_K"]=@1;
        if (!model || (low_decode_ && active_types[size_t(WeightType::q3_k)])) macros[@"LOW_Q3_K"]=@1;
        if (!model || (low_decode_ && active_types[size_t(WeightType::q4_k)])) macros[@"LOW_Q4_K"]=@1;
        options.preprocessorMacros=macros;
        library=[device.gpu newLibraryWithSource:@(shader_source) options:options error:&error];
        if (!library) throw std::runtime_error("Metal source compile failed: "+explanation(error));
    }
    MTLBinaryArchiveDescriptor* archive_desc=[MTLBinaryArchiveDescriptor new];
    if (std::filesystem::is_regular_file(path,ec)) archive_desc.url=url;
    id<MTLBinaryArchive> archive=[device.gpu newBinaryArchiveWithDescriptor:archive_desc error:&error];
    bool changed=false;
    if (!archive && archive_desc.url) {
        archive_desc.url=nil;
        archive=[device.gpu newBinaryArchiveWithDescriptor:archive_desc error:&error];
    }
    auto needed=[&](std::string_view name) {
        if (!model) return true;
        if (name.starts_with("low_") && !low_decode_) return false;
        if (name=="decode_cross_f16" || name=="decode_cross_fused_f16") return throughput && !nano_slots && !diagnostic_logits;
        if (name=="decode_down64_q8_0") return default_q8_decode_;
        if (name=="scale_swiglu_rows") return throughput && !nano_slots;
        if (nano_mma_ && name=="decode_down8_q8_0") return active_types[size_t(WeightType::q8_0)];
        if (name=="decode_cross_fused" && full_model_ && low_decode_ && model->emb.tensor->type==WeightType::q4_0)
            return true;
        if (name.starts_with("decode_down") || name=="decode_cross_fused")
            return full_decode_==FullDecodeRoute::split && active_types[size_t(WeightType::q8_0)];
        if (name=="enc_rms_packed" || name=="enc_gate_packed_q8_0")
            return full_model_ && active_types[size_t(WeightType::q8_0)];
        if (name=="dec_mma8_direct_q4_0") return full_decode_!=FullDecodeRoute::control && active_types[size_t(WeightType::q4_0)];
        if (name=="dec_mma8_direct_q8_0")
            return active_types[size_t(WeightType::q8_0)] && (nano_slots || nano_mma_ || full_decode_!=FullDecodeRoute::control);
        if (name=="enc_attn_pack_96" || name=="enc_attn_mma_packed_96") return nano_throughput_;
        if (name=="enc_attn_mma_padded_160") return false;
        if (name=="enc_attn_mma_160") return full_model_ && full_mma_attention(full_production_);
        if (name=="enc_attn_pack_160")
            return full_model_ && full_packed_attention(full_production_);
        if (name=="enc_attn_mma_direct_160")
            return full_model_ && full_packed_attention(full_production_) && direct_attention_enabled(dynamic_caching_);
        if (name=="enc_attn_mma_packed_160")
            return full_model_ && full_packed_attention(full_production_) && !direct_attention_enabled(dynamic_caching_);
        if (name=="decode_cross_partial_exact") return full_model_ && full_cross_exact();
        if (name=="decode_cross_partial") return full_model_ && !full_cross_exact() && full_cross_splits(full_production_)>1;
        if (name=="decode_cross_merge")
            return full_model_ && ((throughput && !diagnostic_logits) || full_cross_splits(full_production_)>1);
        if (name=="decode_cross_128") return low_decode_ && (!full_model_ || full_cross_splits(false)==1);
        if (name=="decode_self_pair") return low_decode_ || (full_model_ && full_paired_self(full_production_));
        if (name.starts_with("head_tile_mma8_") && full_decode_!=FullDecodeRoute::head8) return false;
        if (name.starts_with("enc_m1_") && (!full_model_ ||
            (!name.starts_with(projection_variant()) && !name.starts_with(gate_variant()) && !name.starts_with(down_variant()))))
            return false;
        for (auto legacy:{"encoder_half_","encoder_gate_half_","encoder_down_half_"})
            if (name.starts_with(legacy)) return false;
        constexpr std::string_view standalone[]={"sub_conv3_s2","sub_pw1_silu","conv_glu_tile","flash_enc_tile",
            "conv_glu_dw_silu","flash_enc","flash_cross","flash_self_gqa","embed_rows","kv_append","lm_head_partial",
            "argmax_advance","slot_init","gemv_batch","qk_norm_rope"};
        if (std::ranges::find(standalone,name)!=std::end(standalone)) return false;
        if ((name.ends_with("attn_160") && model->head!=160) || (name=="enc_attn_96" && model->head!=96)) return false;
        if (!nano_slots && (name.starts_with("dec_rope_page_") || name.starts_with("dec_attn_") ||
            name.starts_with("cross_pack_kv_") || ((name.starts_with("dec_mma") || name.starts_with("dec_gate2_")) &&
            !nano_mma_ && full_decode_==FullDecodeRoute::control) ||
            name=="enc_attn_96_half" || name=="enc_copy_rows" || name=="enc_rope_panel" || name=="enc_store_half" || name=="enc_conv_panel"))
            return false;
        if (nano_slots==4 && (name=="dec_rope_page_q8" || name=="dec_attn_self_q8" || name=="dec_attn_cross_q4" || name=="cross_pack_kv_q4")) return false;
        if (nano_slots==8 && (name=="dec_rope_page_f16" || name=="dec_attn_self_f16" || name=="dec_attn_cross_q8" || name=="cross_pack_kv_q8")) return false;
        if (!diagnostic_logits && (name=="head_reduce_advance" ||
            (name.starts_with("head_tile_") && !name.starts_with("head_tile_max_") && !name.starts_with("head_tile_mma_") &&
             !name.starts_with("head_tile_mma8_")))) return false;
        if (name.starts_with("dec_attn_") || name.starts_with("dec_rope_page_")) return true;
        constexpr std::pair<std::string_view,WeightType> suffixes[]{
            {"_f32",WeightType::f32},{"_f16",WeightType::f16},{"_q4_0",WeightType::q4_0},
            {"_q8_0",WeightType::q8_0},{"_q3_k",WeightType::q3_k},{"_q4_k",WeightType::q4_k},
            {"_q5_k",WeightType::q5_k},{"_q6_k",WeightType::q6_k}};
        for (const auto& [suffix,type]:suffixes) if (name.ends_with(suffix)) return active_types[size_t(type)];
        return true;
    };
    for (auto name:functions) {
        if (!needed(name)) continue;
        MTLComputePipelineDescriptor* desc=[MTLComputePipelineDescriptor new];
        desc.computeFunction=[library newFunctionWithName:@(name.data())];
        if (!desc.computeFunction) throw std::runtime_error("missing Metal entry point "+std::string(name));
        id<MTLComputePipelineState> state=nil;
        if (archive) {
            desc.binaryArchives=@[archive];
            if (archive_desc.url) {
                state=[device.gpu newComputePipelineStateWithDescriptor:desc
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
                if (state) ++hits_;
            }
            if (!state && [archive addComputePipelineFunctionsWithDescriptor:desc error:&error]) changed=true;
        }
        if (!state) state=[device.gpu newComputePipelineStateWithDescriptor:desc
            options:MTLPipelineOptionNone reflection:nil error:&error];
        if (!state || state.threadExecutionWidth!=32 || state.maxTotalThreadsPerThreadgroup<128)
            throw std::runtime_error("Metal pipeline "+std::string(name)+": "+explanation(error));
        if (name.starts_with("low_") && state.maxTotalThreadsPerThreadgroup<
            (name.starts_with("low_head_") ? 256u : name.starts_with("low_dense_") ? 128u : 512u))
            low_decode_=false;
        types_.emplace(name,state);
    }
    if (changed && archive) {
        const auto temp=path.string()+"."+std::to_string(getpid())+".tmp";
        NSURL* tmp=[NSURL fileURLWithPath:@(temp.c_str())];
        if ([archive serializeToURL:tmp error:&error]) std::filesystem::rename(temp,path,ec);
        std::filesystem::remove(temp,ec);
    }
    direct_lane_ok_=false;
    const char* force_fail=std::getenv("SILICONPACE_FORCE_LANE_PROBE_FAIL");
    if (!(force_fail && std::string_view(force_fail)=="1")) {
        auto it=types_.find("probe_simd_lane_map");
        if (it!=types_.end()) {
            auto f_in=device.shared(64*sizeof(float)),h_in=device.shared(64*sizeof(_Float16));
            auto a_in=device.shared(64*sizeof(_Float16)),b_in=device.shared(64*sizeof(_Float16));
            auto f_map=device.shared(32*2*sizeof(float)),h_map=device.shared(32*2*sizeof(float));
            auto mma_out=device.shared(64*sizeof(float));
            auto* fp=static_cast<float*>(f_in.contents());
            auto* hp=static_cast<_Float16*>(h_in.contents());
            auto* ap=static_cast<_Float16*>(a_in.contents());
            auto* bp=static_cast<_Float16*>(b_in.contents());
            for (uint32_t i=0;i<64;++i) {
                const uint32_t r=i/8,c=i%8;
                fp[i]=float(i);
                hp[i]=_Float16(i);
                ap[i]=_Float16(float(r+1)*0.5f+float(c)*0.25f);
                bp[i]=_Float16(float(c+1)*0.25f-float(r)*0.125f);
            }
            id<MTLCommandBuffer> cb=[device.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:it->second];
            [enc setBuffer:f_in.object offset:0 atIndex:0];
            [enc setBuffer:h_in.object offset:0 atIndex:1];
            [enc setBuffer:a_in.object offset:0 atIndex:2];
            [enc setBuffer:b_in.object offset:0 atIndex:3];
            [enc setBuffer:f_map.object offset:0 atIndex:4];
            [enc setBuffer:h_map.object offset:0 atIndex:5];
            [enc setBuffer:mma_out.object offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            bool ok=(cb.status==MTLCommandBufferStatusCompleted);
            if (ok) {
                const auto* fm=static_cast<const float*>(f_map.contents());
                const auto* hm=static_cast<const float*>(h_map.contents());
                for (uint32_t lane=0;lane<32 && ok;++lane) {
                    const uint32_t lrow=(lane/4 & 4)+(lane/2 & 3);
                    const uint32_t lcol=(lane/4 & 2)*2+(lane%2)*2;
                    const float e0=float(lrow*8+lcol),e1=float(lrow*8+lcol+1);
                    if (fm[2*lane]!=e0 || fm[2*lane+1]!=e1 || hm[2*lane]!=e0 || hm[2*lane+1]!=e1) ok=false;
                }
                const auto* mo=static_cast<const float*>(mma_out.contents());
                for (uint32_t r=0;r<8 && ok;++r) {
                    for (uint32_t c=0;c<8 && ok;++c) {
                        float expected=0;
                        for (uint32_t k=0;k<8;++k) expected+=float(ap[r*8+k])*float(bp[k*8+c]);
                        if (mo[r*8+c]!=expected) ok=false;
                    }
                }
            }
            direct_lane_ok_=ok;
        }
    }
    }
}
id<MTLComputePipelineState> Pipelines::get(std::string_view name) const {return types_.at(name);}
std::string_view Pipelines::revision() {return shader_revision;}

Commands::Commands(const Device& device,const Pipelines& pipes,std::string_view diagnostic_window)
    : device_(device),pipes_(pipes) {
    if (auto* counts=Counters::current;counts && counts->capture(diagnostic_window)) window_=diagnostic_window;
    begin();
}
void Commands::begin() {
    cmd_=[device_.queue commandBuffer];
    compute_=[cmd_ computeCommandEncoder];
    if (!compute_) throw std::runtime_error("cannot encode Metal commands");
}
void Commands::commit_family() {
    [compute_ endEncoding];
    diagnostic_batches_.push_back({family_,family_dispatches_,cmd_});
    [cmd_ commit];
    family_dispatches_=0;
}
void Commands::select_family(std::string_view name) {
    if (window_.empty()) return;
    for (auto suffix:{"_q8_0","_q4_0","_q4_k","_q3_k","_q5_k","_q6_k","_f16","_f32"})
        if (name.ends_with(suffix)) {name.remove_suffix(std::string_view(suffix).size());break;}
    if (family_dispatches_ && name!=family_) {
        // Commit in queue order before encoding the next consumer of the same arena.
        commit_family();
        begin();
    }
    family_=name;
    ++family_dispatches_;
}
namespace {
void bind_arguments(id<MTLComputeCommandEncoder> compute,id<MTLComputePipelineState> state,
          std::initializer_list<Buffer> arguments,const void* params,size_t bytes) {
    [compute setComputePipelineState:state];
    NSUInteger i=0;
    for (const auto& b:arguments) {
        if (!b.object || b.offset%4) throw std::runtime_error("invalid Metal argument binding");
        [compute setBuffer:b.object offset:b.offset atIndex:i++];
    }
    if (params) [compute setBytes:params length:bytes atIndex:i];
}
}
void Commands::groups(std::string_view name,std::initializer_list<Buffer> args,MTLSize grid,
                      NSUInteger threads,const void* params,size_t bytes,size_t shared_bytes) {
    select_family(name);
    bind_arguments(compute_,pipes_.get(name),args,params,bytes);
    if (auto* counts=Counters::current) {
        const auto groups=uint64_t(grid.width)*grid.height*grid.depth;
        counts->dispatch(name,groups,groups*threads);
    }
    if (shared_bytes) [compute_ setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [compute_ dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}
void Commands::threads(std::string_view name,std::initializer_list<Buffer> args,size_t count,const Dispatch* p) {
    select_family(name);
    bind_arguments(compute_,pipes_.get(name),args,p,p ? sizeof(*p) : 0);
    if (auto* counts=Counters::current) counts->dispatch(name,(count+127)/128,count);
    [compute_ dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
void Commands::commit() {
    if (!window_.empty()) {commit_family();return;}
    [compute_ endEncoding];
    dispatch_semaphore_t done=dispatch_semaphore_create(0);
    done_=done;
    [cmd_ addCompletedHandler:^(id<MTLCommandBuffer>) {dispatch_semaphore_signal(done);}];
    if (auto* counts=Counters::current) counts->commit();
    [cmd_ commit];
}
double Commands::wait() const {
    if (!window_.empty()) {
        double total=0;
        for (const auto& batch:diagnostic_batches_) {
            [batch.buffer waitUntilCompleted];
            if (batch.buffer.status!=MTLCommandBufferStatusCompleted)
                throw std::runtime_error("Metal diagnostic command failed: "+explanation(batch.buffer.error));
            const double elapsed=1000*(batch.buffer.GPUEndTime-batch.buffer.GPUStartTime);
            if (elapsed<=0) throw std::runtime_error("Metal diagnostic returned an invalid GPU interval");
            Counters::current->family_time(window_,batch.name,elapsed,batch.dispatches);
            total+=elapsed;
        }
        return total;
    }
    dispatch_semaphore_wait(done_,DISPATCH_TIME_FOREVER);
    if (cmd_.status!=MTLCommandBufferStatusCompleted)
        throw std::runtime_error("Metal command failed: "+explanation(cmd_.error));
    return 1000*(cmd_.GPUEndTime-cmd_.GPUStartTime);
}
double Commands::finish(AnePacing::Stage stage) {
    auto* pacing=pipes_.pacing();
    if (pacing) pacing->before_submit(stage);
    commit();
    const auto gpu=wait();
    if (pacing) pacing->completed(stage,gpu);
    return gpu;
}
std::string projection_name(std::string_view prefix,WeightType type) {
    const char* suffix=nullptr;
    switch(type) {
        case WeightType::f32: suffix="f32";break;
        case WeightType::f16: suffix="f16";break;
        case WeightType::q4_0: suffix="q4_0";break;
        case WeightType::q8_0: suffix="q8_0";break;
        case WeightType::q3_k: suffix="q3_k";break;
        case WeightType::q4_k: suffix="q4_k";break;
        case WeightType::q5_k: suffix="q5_k";break;
        case WeightType::q6_k: suffix="q6_k";break;
    }
    if (!suffix) throw std::runtime_error("unsupported projection type");
    return std::string(prefix)+suffix;
}
void qkv_project(Commands& cmd,const Weights& w,Buffer input, Matrix wq,Matrix wk,Matrix wv,
                 Buffer q,Buffer k,Buffer v,uint32_t rows,bool fast_decode) {
    const auto type=wq.tensor->type;
    const auto width=uint32_t(wq.tensor->shape[0]);
    if ((fast_decode && rows>=3 && (!cmd.full_model() || cmd.full_decode()==FullDecodeRoute::split)) ||
        type!=wk.tensor->type || type!=wv.tensor->type || width%128) {
        linear(cmd,w,input,wq,q,rows,nullptr,{},1,0,true,false,fast_decode);
        linear(cmd,w,input,wk,k,rows,nullptr,{},1,0,true,false,fast_decode);
        linear(cmd,w,input,wv,v,rows,nullptr,{},1,0,true,false,fast_decode);
        return;
    }
    Dispatch p{};
    p.rows=rows;p.in_width=width;p.origin=wq.rows;p.extent=wk.rows;p.out_width=wq.rows+wk.rows+wv.rows;
    p.weight_stride=row_bytes(type,width);
    cmd.groups(projection_name("decode_qkv_",type),{input,w.bind(wq),w.bind(wk),w.bind(wv),q,k,v},
               MTLSizeMake((p.out_width+3)/4,(rows+3)/4,1),128,&p,sizeof(p));
}
void dense(Commands& cmd,Buffer x,Buffer w,Buffer b,Buffer residual,Buffer y,
           uint32_t rows,uint32_t in,uint32_t out,WeightType type,uint32_t flags,float scale,bool batch,uint32_t output_freq,bool fast_decode) {
    Dispatch p{};
    p.rows=rows; p.in_width=in; p.out_width=out; p.type=uint32_t(type);
    p.weight_stride=row_bytes(type,in); p.flags=flags; p.scale=scale;p.output_freq=output_freq;
    std::string_view name="gemv";
    MTLSize groups=MTLSizeMake((out+3)/4,rows,1);
    std::string specialized;
    NSUInteger threads=128;
    // Wide decoder down projections retain FP32 operands. Reuse each Q8 block over the active rows.
    if (fast_decode && (cmd.full_decode()==FullDecodeRoute::split || cmd.nano_throughput()) &&
        (flags&8) && type==WeightType::q8_0 && in==3072 && out==1024) {
        if (cmd.nano_throughput() || rows==2 || (rows>=20 && rows<=32)) {
            const uint32_t tile=rows==2 ? 2 : 8;
            cmd.groups(rows==2 ? "decode_down2_q8_0" : "decode_down8_q8_0",{x,w,b,residual,y},
                       MTLSizeMake(out/4,(rows+tile-1)/tile,1),128,&p,sizeof(p));
            return;
        }
        if (rows>32 && rows<=64 && cmd.default_q8_decode()) {
            cmd.groups("decode_down64_q8_0",{x,w,b,residual,y},MTLSizeMake(out/32,1,1),128,&p,sizeof(p));
            return;
        }
    }
    if (fast_decode && rows>=3 && rows<=(cmd.adaptive() ? 64u : 32u) && in%32==0 && !(flags&8)) {
        if (cmd.full_decode()==FullDecodeRoute::tail && rows>16 && rows<=24 && !output_freq) {
            p.rows=16;
            auto first=projection_name("dec_mma_",type);
            const auto grid=MTLSizeMake((out+63)/64,1,1);
            cmd.groups(first,{x,w,b,residual,y,b},grid,64,&p,sizeof(p));
            p.rows=rows-16;
            auto tail=(type==WeightType::q8_0 && direct_dec8_enabled() && cmd.direct_lane_ok())
                ? std::string("dec_mma8_direct_q8_0") : projection_name("dec_mma8_",type);
            const size_t offset=size_t(16)*out*4,tail_bytes=size_t(rows-16)*out*4;
            auto add=(flags&2) ? residual.sub(offset,tail_bytes) : residual;
            cmd.groups(tail,{x.sub(size_t(16)*in*4,size_t(rows-16)*in*4),w,b,add,y.sub(offset,tail_bytes)},
                       grid,128,&p,sizeof(p));
            return;
        }
        const uint32_t tile=rows<=8 ? 8 : 16;
        const bool direct=type==WeightType::q8_0 || (type==WeightType::q4_0 && cmd.full_model());
        specialized=(tile==8 && direct && direct_dec8_enabled() && cmd.direct_lane_ok())
            ? projection_name("dec_mma8_direct_",type)
            : projection_name(tile==8 ? "dec_mma8_" : "dec_mma_",type);
        const auto grid=MTLSizeMake((out+63)/64,(rows+tile-1)/tile,1);
        if (tile==8) cmd.groups(specialized,{x,w,b,residual,y},grid,128,&p,sizeof(p));
        else cmd.groups(specialized,{x,w,b,residual,y,b},grid,64,&p,sizeof(p));
        return;
    }
    if (batch && rows>=16 && rows<=32 && in%32==0 && out>=8192 && !(flags&8)) {
        specialized=projection_name("decode_small_half_",type);
        cmd.groups(specialized,{x,w,b,residual,y,b},MTLSizeMake((out+63)/64,(rows+15)/16,1),64,&p,sizeof(p));
        return;
    }
    if (in%128==0 && ((batch && rows<=32) || rows<8)) {
        specialized=projection_name(rows<=2 ? "decode_gemv_" : "decode_small_m_",type);
        if (rows<=2 && in<=4096 && type==WeightType::q4_k) specialized="dec_mv_q4_k";
        name=specialized;
        groups=MTLSizeMake((out+3)/4,rows<=2 ? rows : (rows+3)/4,1);
    } else if (rows>=32 && in%32==0) {
        if (!(flags&8)) {
            const auto kernel=cmd.full_model() ? projection_variant() : "enc_mm_";
            const uint32_t tile=kernel=="enc_m1_r64_" ? 64 : 32;
            specialized=projection_name(kernel,type);
            cmd.groups(specialized,{x,w,b,residual,y,b},MTLSizeMake((out+63)/64,(rows+tile-1)/tile,1),tile*4,&p,sizeof(p));
            return;
        }
        const uint32_t tile=rows>=96 ? 64u : 32u;
        specialized=projection_name(tile==64 ? "encoder64_" : "encoder32_",type);
        name=specialized;
        groups=MTLSizeMake((out+63)/64,(rows+tile-1)/tile,1);
        threads=tile*4;
    } else if (rows>=8) {
        switch (type) {
            case WeightType::f32: name="gemm_f32";break;
            case WeightType::f16: name="gemm_f16";break;
            case WeightType::q8_0: name="gemm_q8_0";break;
            case WeightType::q4_0: name="gemm_q4_0";break;
            case WeightType::q4_k: name="gemm_q4_k";break;
            case WeightType::q5_k: name="gemm_q5_k";break;
            case WeightType::q6_k: name="gemm_q6_k";break;
            case WeightType::q3_k: name="gemm_q3_k";break;
        }
        groups=MTLSizeMake((out+31)/32,(rows+31)/32,1);
    }
    cmd.groups(name,{x,w,b,residual,y},groups,threads,&p,sizeof(p));
}
void linear(Commands& cmd,const Weights& weights,Buffer x,Matrix m,Buffer y,uint32_t rows,
            const Tensor* bias,Buffer residual,float scale,size_t bias_first,bool batch,bool wide,bool fast_decode) {
    const uint32_t flags=(bias ? 1u : 0u) | (residual.object ? 2u : 0u) | (wide ? 8u : 0u);
    dense(cmd,x,weights.bind(m),weights.bind(bias,bias_first*sizeof(float)),
          residual.object ? residual : weights.null(),y,rows,uint32_t(m.tensor->shape[0]),
          m.rows,m.tensor->type,flags,scale,batch,0,fast_decode);
}
void rms(Commands& cmd,Buffer x,Buffer gamma,Buffer y,uint32_t rows,uint32_t width,float eps) {
    Dispatch p{};
    p.in_width=width;p.epsilon=eps;
    cmd.groups("rms_rows",{x,gamma,y},MTLSizeMake(rows,1,1),32,&p,sizeof(p));
}
void rope(Commands& cmd,Buffer x,Buffer gamma,Buffer state,uint32_t rows,uint32_t heads,
          uint32_t width,float eps,float theta,uint32_t position_mode) {
    Dispatch p{};
    p.heads=heads;p.head_dim=width;p.epsilon=eps;p.theta=theta;p.flags=position_mode;
    cmd.groups("qk_norm_rope",{x,gamma,state},MTLSizeMake(rows*heads,1,1),32,&p,sizeof(p));
}
void pack_swiglu(Commands& cmd,Buffer input,Buffer packed,Buffer scales,uint32_t rows,uint32_t width) {
    Dispatch p{};
    p.in_width=width;
    cmd.groups("scale_swiglu_rows",{input,packed,scales},MTLSizeMake(rows,1,1),128,&p,sizeof(p));
}
void dense_scaled_swiglu(Commands& cmd,Buffer packed,Buffer scales,Buffer weights,Buffer bias,Buffer residual,
                         Buffer output,uint32_t rows,uint32_t in,uint32_t out,WeightType type,uint32_t flags,float scale) {
    Dispatch p{};
    p.rows=rows;p.in_width=in;p.out_width=out;
    p.weight_stride=row_bytes(type,in);p.flags=flags;p.scale=scale;
    cmd.groups(projection_name(cmd.full_model()?down_variant():"enc_down_",type),{packed,weights,bias,residual,output,scales},
               MTLSizeMake((out+63)/64,(rows+31)/32,1),128,&p,sizeof(p));
}
void feed_forward(Commands& cmd,const Weights& weights,const FeedForward& ff,
                  Buffer x,Buffer h,Buffer gate,Buffer up,uint32_t rows,uint32_t width,float eps,float scale,bool batch,
                  Buffer packed,Buffer row_scales,Buffer tile_max,bool fast_decode) {
    const auto type=ff.gate.tensor->type;
    const bool half=packed.object!=nil;
    auto gate_kernel=cmd.full_model()?gate_variant():"enc_gate2_";
    if (half && cmd.full_model() && gate_kernel=="enc_gate2_" && width%32==0 &&
        type==WeightType::q8_0 && type==ff.up.tensor->type) {
        gate_kernel="enc_gate_packed_";
        Dispatch p{};
        p.in_width=width;p.rows=rows;p.epsilon=eps;
        cmd.groups("enc_rms_packed",{x,weights.bind(ff.norm),h},MTLSizeMake(rows,1,1),32,&p,sizeof(p));
    } else rms(cmd,x,weights.bind(ff.norm),h,rows,width,eps);
    const bool small=batch && rows<=32;
    const bool tiled=rows>=32 && width%32==0 && (!batch || rows>32);
    const bool decoder_tile=fast_decode && rows>=3 && width%32==0 &&
        (rows<=16 || (rows<=32 && (cmd.nano_throughput() || type==WeightType::q4_0 || type==WeightType::q8_0)) ||
         (cmd.adaptive() && type==WeightType::q8_0 && rows<=64));
    if ((half || decoder_tile || tiled || (small && width%128==0)) && type==ff.up.tensor->type) {
        Dispatch p{};
        p.rows=rows;p.in_width=width;p.out_width=ff.gate.rows;
        p.flags=(ff.gate_bias?1u:0) | (ff.up_bias?2u:0);
        p.weight_stride=row_bytes(type,width);
        const uint32_t tile_rows=decoder_tile ? 16u : half ? (gate_kernel=="enc_m1_gate32_"?32u:64u) : rows>=96 ? 64u : 32u;
        const auto name=half ? gate_kernel : decoder_tile ? "dec_gate2_" :
            (tiled ? (tile_rows==64 ? "encoder_gate64_" : "encoder_gate32_") : "decode_gate_up_");
        const bool matrix=half || decoder_tile || tiled;
        const auto grid=MTLSizeMake(matrix ? (p.out_width+31)/32 : (p.out_width+3)/4,
                                    matrix ? (rows+tile_rows-1)/tile_rows : (rows+3)/4,1);
        const auto gate_bias=weights.bind(ff.gate_bias),up_bias=weights.bind(ff.up_bias,ff.up_bias_first*4);
        if (half) cmd.groups(projection_name(name,type),
            {h,weights.bind(ff.gate),weights.bind(ff.up),gate_bias,up_bias,gate,tile_max},grid,tile_rows*4,&p,sizeof(p));
        else cmd.groups(projection_name(name,type),
            {h,weights.bind(ff.gate),weights.bind(ff.up),gate_bias,up_bias,gate},grid,matrix ? tile_rows*4 : 128,&p,sizeof(p));
    } else {
        linear(cmd,weights,h,ff.gate,gate,rows,ff.gate_bias,{},1,0,batch);
        linear(cmd,weights,h,ff.up,up,rows,ff.up_bias,{},1,ff.up_bias_first,batch);
        cmd.threads("gate_up_swiglu",{gate,up},size_t(rows)*ff.gate.rows);
    }
    if (half) {
        Dispatch p{};
        p.in_width=ff.gate.rows;
        cmd.groups("enc_pack_down_input",{gate,tile_max,packed,row_scales},MTLSizeMake(rows,1,1),128,&p,sizeof(p));
        const uint32_t flags=(ff.down_bias ? 1u : 0u)|2;
        dense_scaled_swiglu(cmd,packed,row_scales,weights.bind(ff.down),weights.bind(ff.down_bias),x,x,
                            rows,uint32_t(ff.down.tensor->shape[0]),ff.down.rows,ff.down.tensor->type,flags,scale);
    } else if (fast_decode && rows>24 && rows<=(cmd.adaptive() ? 64u : 32u) &&
               ff.gate.rows==3072 && width==1024 &&
               (cmd.nano_throughput() || cmd.full_model()) &&
               (ff.down.tensor->type==WeightType::q8_0 || ff.down.tensor->type==WeightType::q4_0)) {
        // A 32-row MMA tile amortizes packing only above 24 rows.
        // Gate/up is complete. Reuse up for packed activations and h for row scales.
        pack_swiglu(cmd,gate,up,h,rows,ff.gate.rows);
        dense_scaled_swiglu(cmd,up,h,weights.bind(ff.down),weights.bind(ff.down_bias),x,x,
                            rows,ff.gate.rows,width,ff.down.tensor->type,ff.down_bias ? 3u : 2u,scale);
    } else {
        linear(cmd,weights,gate,ff.down,x,rows,ff.down_bias,x,scale,0,batch,true,fast_decode);
    }
}
}
