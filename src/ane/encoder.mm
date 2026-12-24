#include "encoder.hpp"
#include "bench/counters.hpp"
#include "output/writers.hpp"
#import <CoreML/CoreML.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mach/mach.h>
#include <map>
#include <sstream>
#include <stdexcept>

namespace flash {
namespace {
NSURL* url(const std::filesystem::path& directory,const char* file) {
    return [NSURL fileURLWithPath:@((directory/file).c_str())];
}
NSDictionary* matching_manifest(const std::filesystem::path& directory,std::string_view sha) {
    NSData* bytes=[NSData dataWithContentsOfURL:url(directory,"encoder-m3500.json")];
    id json=bytes ? [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nullptr] : nil;
    if (![json isKindOfClass:NSDictionary.class]) return nil;
    NSDictionary* info=json;
    NSString* digest=info[@"source_gguf_sha256"];
    if (![digest isKindOfClass:NSString.class] || sha!=digest.UTF8String ||
        ![info[@"schema_version"] isEqual:@1] || ![info[@"layers"] isEqual:@48] ||
        ![info[@"mel_bucket"] isEqual:@3500] || ![info[@"encoder_bucket"] isEqual:@438] ||
        ![info[@"width"] isEqual:@1280]) return nil;
    return info;
}
MLModelConfiguration* configuration() {
    auto conf=[MLModelConfiguration new];
    conf.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    return conf;
}
std::string error_text(NSError* error) {
    const auto* text=error.localizedDescription.UTF8String;
    return text ? text : "unknown Core ML error";
}
MLModel* load_model(const std::filesystem::path& directory) {
    NSError* error=nil;
    MLModel* model=[MLModel modelWithContentsOfURL:url(directory,"encoder-m3500.mlmodelc")
                                     configuration:configuration() error:&error];
    if (!model) throw std::runtime_error("Core ML load: "+error_text(error));
    return model;
}
uint64_t footprint() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&count)!=KERN_SUCCESS) return 0;
    return vm.phys_footprint;
}
const char* device_name(id<MLComputeDeviceProtocol> device) {
    if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]]) return "ane";
    if ([device isKindOfClass:[MLCPUComputeDevice class]]) return "cpu";
    if ([device isKindOfClass:[MLGPUComputeDevice class]]) return "gpu";
    return "unknown";
}
}

struct AneEncoder::Impl {
    struct Request {
        __strong MLMultiArray* input;
        __strong MLMultiArray* valid;
        __strong MLDictionaryFeatureProvider* features;
    };
    __strong MLModel* model;
    std::array<Request,2> requests{};
    size_t inflight=0;
    double load_ms=0;
    uint64_t load_delta=0;
};

bool AneEncoder::has_package(const std::filesystem::path& directory,std::string_view sha,bool managed) {
    @autoreleasepool {
        auto manifest=matching_manifest(directory,sha);
        const auto compiled=directory/"encoder-m3500.mlmodelc";
        std::error_code ec;
        if (!manifest || !std::filesystem::is_directory(compiled,ec)) return false;
        if (!managed) return true;
        NSDictionary* identity=manifest[@"compiled"];
        if (![manifest[@"stages"] isEqual:@6] || ![manifest[@"weight_encoding"] isEqual:@"w8-channel"] ||
            ![identity isKindOfClass:NSDictionary.class]) return false;
        NSArray* entries=identity[@"files"];
        if (![entries isKindOfClass:NSArray.class] || !entries.count) return false;
        // Detect incomplete or truncated cache entries without hashing 2 GB on every launch.
        for (NSDictionary* entry in entries) {
            if (![entry isKindOfClass:NSDictionary.class]) return false;
            NSString* name=entry[@"path"];
            NSNumber* size=entry[@"bytes"];
            if (![name isKindOfClass:NSString.class] || [name isAbsolutePath] ||
                [name.pathComponents containsObject:@".."] || ![size isKindOfClass:NSNumber.class]) return false;
            if (std::filesystem::file_size(compiled/name.fileSystemRepresentation,ec)!=size.unsignedLongLongValue || ec)
                return false;
        }
        return true;
    }
}

void AneEncoder::preload(const std::filesystem::path& directory) {
    @autoreleasepool {load_model(directory);}
}

AneEncoder::AneEncoder(const std::filesystem::path& directory,std::string_view source_sha256,size_t inflight)
    : impl_(std::make_unique<Impl>()) {
    if (!inflight || inflight>impl_->requests.size()) throw std::invalid_argument("Core ML requires one or two request contexts");
    impl_->inflight=inflight;
    @autoreleasepool {
        const auto start=Clock::now();
        const auto before=footprint();
        if (!matching_manifest(directory,source_sha256))
            throw std::runtime_error("missing or incompatible Core ML manifest for the Full GGUF and bucket");
        impl_->model=load_model(directory);
        NSError* error=nil;
        for (size_t i=0;i<inflight;++i) {
            auto& request=impl_->requests[i];
            request.input=[[MLMultiArray alloc] initWithShape:@[@1,@3500,@128] dataType:MLMultiArrayDataTypeFloat32 error:&error];
            request.valid=[[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32 error:&error];
            if (!request.input || !request.valid || request.input.strides[2].integerValue!=1 ||
                request.input.strides[1].integerValue!=128) throw std::runtime_error("unsupported Core ML input layout: "+error_text(error));
            request.features=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"mel":[MLFeatureValue featureValueWithMultiArray:request.input],
                @"valid_m":[MLFeatureValue featureValueWithMultiArray:request.valid]} error:&error];
            if (!request.features) throw std::runtime_error("Core ML input: "+error_text(error));
        }
        const auto after=footprint();
        impl_->load_delta=after>before ? after-before : 0;
        impl_->load_ms=milliseconds(start);
    }
}
AneEncoder::~AneEncoder()=default;
double AneEncoder::load_ms() const {return impl_->load_ms;}
uint64_t AneEncoder::load_footprint_delta() const {return impl_->load_delta;}

AnePrediction AneEncoder::predict(std::span<const float> mel,uint32_t frames,bool inspect_padding,size_t slot) {
    if (!frames || frames>mel_bucket || mel.size()!=size_t(frames)*128)
        throw std::runtime_error("normalized Mel input exceeds the Core ML bucket");
    if (slot>=impl_->inflight) throw std::invalid_argument("unallocated Core ML request context");
    @autoreleasepool {
        auto& request=impl_->requests[slot];
        const auto staging=Clock::now();
        auto* input=static_cast<float*>(request.input.dataPointer);
        std::memcpy(input,mel.data(),mel.size_bytes());
        std::fill(input+mel.size(),input+mel_bucket*128,0.0f);
        *static_cast<int32_t*>(request.valid.dataPointer)=int32_t(frames);
        AnePrediction result;
        result.convert_ms=milliseconds(staging);
        result.predict_start=Clock::now();
        dispatch_semaphore_t done=dispatch_semaphore_create(0);
        __block id<MLFeatureProvider> prediction=nil;
        __block NSError* failure=nil;
        __block Clock::time_point end;
        [impl_->model predictionFromFeatures:request.features
            completionHandler:^(id<MLFeatureProvider> output,NSError* error) {
                end=Clock::now();
                prediction=output;
                failure=error;
                dispatch_semaphore_signal(done);
            }];
        dispatch_semaphore_wait(done,DISPATCH_TIME_FOREVER);
        result.predict_end=end;
        result.predict_ms=std::chrono::duration<double,std::milli>(result.predict_end-result.predict_start).count();
        if (!prediction) throw std::runtime_error("Core ML prediction: "+error_text(failure));
        const auto start=Clock::now();
        MLMultiArray* output=[prediction featureValueForName:@"encoded"].multiArrayValue;
        if (!output || output.dataType!=MLMultiArrayDataTypeFloat32 || ![output.shape isEqual:@[@1,@438,@1280]])
            throw std::runtime_error("unexpected Core ML encoder output shape or data type");
        const auto count=(frames+7)/8;
        const auto row_stride=output.strides[1].unsignedIntegerValue;
        const auto col_stride=output.strides[2].unsignedIntegerValue;
        const auto* source=static_cast<const float*>(output.dataPointer);
        result.rows.resize(size_t(count)*width);
        for (size_t i=0;i<count;++i) {
            const auto* src=source+i*row_stride;
            auto* dest=result.rows.data()+i*width;
            if (col_stride==1) std::memcpy(dest,src,width*sizeof(float));
            else for (size_t j=0;j<width;++j) dest[j]=src[j*col_stride];
        }
        if (!std::ranges::all_of(result.rows,[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Core ML encoder produced nonfinite valid rows");
        if (inspect_padding) for (size_t i=count;i<row_bucket;++i) for (size_t j=0;j<width;++j) {
            const auto x=source[i*row_stride+j*col_stride];
            if (!std::isfinite(x)) throw std::runtime_error("Core ML encoder produced nonfinite padded rows");
            result.padded_max=std::max(result.padded_max,std::abs(x));
        }
        result.convert_ms+=milliseconds(start);
        result.observed_footprint=footprint();
        return result;
    }
}

std::string AneEncoder::compute_plan_json(const std::filesystem::path& directory) {
    @autoreleasepool {
        dispatch_semaphore_t done=dispatch_semaphore_create(0);
        __block MLComputePlan* plan=nil;
        __block NSError* failure=nil;
        [MLComputePlan loadContentsOfURL:url(directory,"encoder-m3500.mlmodelc") configuration:configuration()
                     completionHandler:^(MLComputePlan* value,NSError* error) {
            plan=value;failure=error;dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done,DISPATCH_TIME_FOREVER);
        if (!plan) throw std::runtime_error("MLComputePlan load: "+error_text(failure));
        MLComputePlan* loaded=plan;
        std::map<std::string,size_t> devices;
        std::ostringstream listing;
        size_t count=0;
        auto visit=[&](auto&& visit,MLModelStructureProgramBlock* block,std::string_view path) -> void {
            for (MLModelStructureProgramOperation* operation in block.operations) @autoreleasepool {
                auto usage=[loaded computeDeviceUsageForMLProgramOperation:operation];
                auto cost=[loaded estimatedCostOfMLProgramOperation:operation];
                const auto* device=device_name(usage.preferredComputeDevice);
                ++devices[device];
                listing<<(count++?",":"")<<"{\"op\":"<<json_string(operation.operatorName.UTF8String)
                       <<",\"output\":"<<json_string(operation.outputs.firstObject.name.UTF8String ?: "")
                       <<",\"model_path\":"<<json_string(path)
                       <<",\"preferred\":"<<json_string(device)<<",\"supported\":[";
                bool first=true;
                for (id<MLComputeDeviceProtocol> supported in usage.supportedComputeDevices) {
                    listing<<(first?"":",")<<json_string(device_name(supported));first=false;
                }
                listing<<"],\"cost\":";
                if (cost && std::isfinite(cost.weight)) listing<<cost.weight;
                else listing<<"null";
                listing<<'}';
                for (MLModelStructureProgramBlock* child in operation.blocks) visit(visit,child,path);
            }
        };
        auto walk=[&](auto&& walk,MLModelStructure* structure,const std::string& path) -> void {
            if (auto main=structure.program.functions[@"main"].block) visit(visit,main,path);
            if (auto pipeline=structure.pipeline) {
                for (NSUInteger i=0;i<pipeline.subModels.count;++i) {
                    const auto* name=pipeline.subModelNames[i].UTF8String;
                    walk(walk,pipeline.subModels[i],path+"/"+(name?name:"stage"));
                }
            }
        };
        walk(walk,loaded.modelStructure,"main");
        if (!count) throw std::runtime_error("Core ML plan has no executable program");
        std::ostringstream json;
        json<<"{\"configuration\":\"cpuAndNeuralEngine\",\"preferred_device_counts\":{";
        bool first=true;
        for (auto& [device,total]:devices) {json<<(first?"":",")<<json_string(device)<<':'<<total;first=false;}
        json<<"},\"operations\":["<<listing.str()<<"]}";
        return json.str();
    }
}
}
