#pragma once
#include "ane/pacing.hpp"
#include "device.hpp"
#include "abi.h"
#include <initializer_list>
#include <string>
#include <unordered_map>

namespace flash {
enum class FullDecodeRoute {control,mma,split,tail,head8};
class Pipelines {
public:
    Pipelines(const Device& device,std::filesystem::path cache,const Cohere* model=nullptr,
              uint32_t nano_slots=0,bool diagnostic_logits=false,bool throughput=false,AnePacing* pacing=nullptr);
    id<MTLComputePipelineState> get(std::string_view name) const;
    static std::string_view revision();
    bool nano_throughput() const {return nano_throughput_;}
    bool nano_mma() const {return nano_mma_;}
    bool low_decode() const {return low_decode_;}
    bool precompiled() const {return precompiled_;}
    unsigned hits() const { return hits_; }
    size_t size() const {return types_.size();}
    bool full_model() const {return full_model_;}
    bool full_production() const {return full_production_;}
    bool default_q8_decode() const {return default_q8_decode_;}
    bool dynamic_caching() const {return dynamic_caching_;}
    bool direct_lane_ok() const {return direct_lane_ok_;}
    FullDecodeRoute full_decode() const {return full_decode_;}
    // Share compiled Metal objects, never a previous request's controller.
    Pipelines for_request(AnePacing& pacing) const {
        Pipelines copy=*this;
        copy.pacing_=&pacing;
        return copy;
    }
    AnePacing* pacing() const {return pacing_;}
    bool adaptive() const {return pacing_ && pacing_->adaptive();}
private:
    std::unordered_map<std::string_view,id<MTLComputePipelineState>> types_;
    bool precompiled_=false;
    unsigned hits_=0;
    bool low_decode_=false,nano_throughput_=false,nano_mma_=false;
    bool full_model_=false;
    bool full_production_=false,default_q8_decode_=false,dynamic_caching_=false,direct_lane_ok_=false;
    FullDecodeRoute full_decode_=FullDecodeRoute::control;
    AnePacing* pacing_;
};
class Commands {
public:
    Commands(const Device& device,const Pipelines& pipes,std::string_view diagnostic_window={});
    void groups(std::string_view kernel,std::initializer_list<Buffer> bufs,
                MTLSize grid,NSUInteger threads,const void* params=nullptr,size_t bytes=0,size_t shared_bytes=0);
    void threads(std::string_view kernel,std::initializer_list<Buffer> bufs,
                 size_t count,const Dispatch* p=nullptr);
    void commit();
    double wait() const;
    double finish(AnePacing::Stage stage=AnePacing::Stage::cross);
    bool nano_throughput() const {return pipes_.nano_throughput();}
    bool adaptive() const {return pipes_.adaptive();}
    bool full_model() const {return pipes_.full_model();}
    bool default_q8_decode() const {return pipes_.default_q8_decode();}
    bool dynamic_caching() const {return pipes_.dynamic_caching();}
    bool direct_lane_ok() const {return pipes_.direct_lane_ok();}
    FullDecodeRoute full_decode() const {return pipes_.full_decode();}
private:
    void begin();
    void select_family(std::string_view name);
    void commit_family();
    struct FamilyBatch {
        std::string name;
        uint64_t dispatches;
        __strong id<MTLCommandBuffer> buffer;
    };
    const Device& device_;
    const Pipelines& pipes_;
    std::string window_,family_;
    uint64_t family_dispatches_=0;
    std::vector<FamilyBatch> diagnostic_batches_;
    __strong id<MTLCommandBuffer> cmd_;
    __strong dispatch_semaphore_t done_;
    __strong id<MTLComputeCommandEncoder> compute_;
};
std::string projection_name(std::string_view prefix,WeightType type);
bool full_mma_attention(bool production);
bool full_packed_attention(bool production);
bool direct_attention_enabled(bool dynamic_caching);
bool direct_dec8_enabled();
uint32_t full_cross_splits(bool production);
bool full_cross_exact();
bool full_paired_self(bool production);
void qkv_project(Commands& cmd,const Weights& w,Buffer input,Matrix wq,Matrix wk,Matrix wv,
                 Buffer q,Buffer k,Buffer v,uint32_t rows,bool fast_decode=false);
void dense(Commands& cmd,Buffer x,Buffer w,Buffer bias,Buffer residual,Buffer y,
           uint32_t rows,uint32_t in,uint32_t out,WeightType type,uint32_t flags=0,float scale=1,bool batch=false,
           uint32_t output_freq=0,bool fast_decode=false);
void linear(Commands& cmd,const Weights& weights,Buffer x,Matrix matrix,Buffer y,uint32_t rows,
            const Tensor* bias=nullptr,Buffer residual={},float scale=1,size_t bias_first=0,bool batch=false,bool wide=false,
            bool fast_decode=false);
void rms(Commands& cmd,Buffer x,Buffer gamma,Buffer y,uint32_t rows,uint32_t width,float eps);
void rope(Commands& cmd,Buffer x,Buffer gamma,Buffer state,uint32_t rows,uint32_t heads,
          uint32_t width,float eps,float theta,uint32_t position_mode);
void pack_swiglu(Commands& cmd,Buffer input,Buffer packed,Buffer scales,uint32_t rows,uint32_t width);
void dense_scaled_swiglu(Commands& cmd,Buffer packed,Buffer scales,Buffer weights,Buffer bias,Buffer residual,
                         Buffer output,uint32_t rows,uint32_t in,uint32_t out,WeightType type,uint32_t flags,float scale);
void feed_forward(Commands& cmd,const Weights& weights,const FeedForward& ff,
                  Buffer x,Buffer h,Buffer gate,Buffer up,uint32_t rows,uint32_t width,float eps,float scale,bool batch=false,
                  Buffer packed={},Buffer row_scales={},Buffer tile_max={},bool fast_decode=false);
}
