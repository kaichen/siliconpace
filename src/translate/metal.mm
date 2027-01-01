#include "metal.hpp"
#include "translate_shaders.hpp"
#import <Metal/Metal.h>
#include <unordered_map>

namespace {
struct Buffers {
    id<MTLBuffer> weights, scales;
};
id<MTLDevice> device;
id<MTLCommandQueue> queue;
id<MTLComputePipelineState> pipeline, activation;
std::unordered_map<const void *, Buffers> cache;
id<MTLBuffer> input, scales, outputs[3];

bool reserve(id<MTLBuffer> __strong &buffer, size_t bytes) {
    if (buffer.length < bytes)
        buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return buffer != nil;
}
}

uint64_t projections = 0;
double gpu_seconds = 0;

bool enable_metal() {
    device = MTLCreateSystemDefaultDevice();
    if (!device) return false;
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:@(translation_shader) options:nil error:&error];
    if (!lib) { NSLog(@"%@", error); return false; }
    auto desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = [lib newFunctionWithName:@"project"];
    auto archiveDesc = [MTLBinaryArchiveDescriptor new];
    NSURL *dir = [NSFileManager.defaultManager URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
    NSURL *url = [dir URLByAppendingPathComponent:@"siliconpace-translate-v2.metalarc"];
    if ([NSFileManager.defaultManager fileExistsAtPath:url.path]) archiveDesc.url = url;
    auto archive = [device newBinaryArchiveWithDescriptor:archiveDesc error:nil];
    if (!archive && archiveDesc.url) {
        archiveDesc.url = nil;
        archive = [device newBinaryArchiveWithDescriptor:archiveDesc error:nil];
    }
    if (archive) desc.binaryArchives = @[archive];
    pipeline = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                  reflection:nil error:&error];
    if (!pipeline) { NSLog(@"%@", error); return false; }
    if (!archiveDesc.url) [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    desc.computeFunction = [lib newFunctionWithName:@"swiglu"];
    activation = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                    reflection:nil error:&error];
    if (!activation) { NSLog(@"%@", error); return false; }
    if (!archiveDesc.url && [archive addComputePipelineFunctionsWithDescriptor:desc error:nil])
        [archive serializeToURL:url error:nil];
    queue = [device newCommandQueue];
    return queue != nil;
}

bool use_gpu = true;
extern "C" bool pt_gpu() { return use_gpu && queue != nil; }
void reset_weights() { cache.clear(); }

// Only the calling inference thread enters Metal. A failed command leaves the
// Rust outputs untouched, so the caller can recompute with the native kernels.
extern "C" bool pt_project(const Projection *jobs, size_t count, const int8_t *q, const float *sa,
                           uint32_t m, uint32_t k, uint32_t group, bool packed) {
    @autoreleasepool {
        if (count != 3) return false;
        bool ffn = !jobs[0].output;
        uint32_t hidden = ffn ? jobs[0].n : k;
        size_t bytes = size_t(m)*std::max(k,hidden);
        if (!queue || !reserve(input, bytes) || !reserve(scales, bytes/group*4)) return false;
        memcpy(input.contents, q, size_t(m)*k);
        memcpy(scales.contents, sa, size_t(m)*k/group*4);
        for (size_t i=0; i<count; ++i) {
            auto &j = jobs[i];
            uint32_t cols = i == 2 ? hidden : k;
            auto &b = cache[j.weights];
            if (!b.weights || !b.scales) {
                b.weights = [device newBufferWithBytes:j.weights length:size_t(j.n)*cols*j.bits/8 options:0];
                b.scales = [device newBufferWithBytes:j.scales length:size_t(j.n)*cols/group*2 options:0];
            }
            if (!b.weights || !b.scales || !reserve(outputs[i], size_t(m)*j.n*4)) return false;
        }
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:scales offset:0 atIndex:1];
        for (size_t i=0; i<count; ++i) {
            auto &j = jobs[i];
            uint32_t cols = i == 2 ? hidden : k;
            auto &b = cache.at(j.weights);
            struct { uint32_t m,k,group,packed,n,bits; float mul; int8_t lut[4]; }
                p{m,cols,group,packed,j.n,j.bits,j.mul,{}};
            memcpy(p.lut, j.lut, 4);
            if (ffn && i == 2) {
                [enc setComputePipelineState:activation];
                [enc setBuffer:outputs[0] offset:0 atIndex:0];
                [enc setBuffer:outputs[1] offset:0 atIndex:1];
                [enc setBuffer:input offset:0 atIndex:2];
                [enc setBuffer:scales offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof p atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hidden/64,m,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:input offset:0 atIndex:0];
                [enc setBuffer:scales offset:0 atIndex:1];
            }
            [enc setBuffer:b.weights offset:0 atIndex:2];
            [enc setBuffer:b.scales offset:0 atIndex:3];
            [enc setBuffer:outputs[i] offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(j.n/8,(m+7)/8,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { queue = nil; return false; }
        gpu_seconds += cb.GPUEndTime - cb.GPUStartTime;
        projections += count;
        for (size_t i=ffn ? 2 : 0; i<count; ++i)
            memcpy(jobs[i].output, outputs[i].contents, size_t(m)*jobs[i].n*4);
        return true;
    }
}
