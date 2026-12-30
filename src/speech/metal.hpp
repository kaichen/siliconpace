#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ming {
using u32 = uint32_t;
using BF = uint16_t;
using Pipeline = id<MTLComputePipelineState>;

inline float f32(BF x) { return std::bit_cast<float>(u32(x) << 16); }
inline BF bf(float x) {
    auto b = std::bit_cast<u32>(x);
    return BF((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

struct Buffer {
    id<MTLBuffer> object = nil;
    size_t offset = 0;
    template <typename T = BF> T *data() const {
        return reinterpret_cast<T *>(static_cast<char *>(object.contents) + offset);
    }
    Buffer at(size_t elements) const { return {object, offset + elements * sizeof(BF)}; }
};

struct Linear {
    Buffer weight, scale, offset, bias;
    u32 in, out, bits;
    void embed(int token, BF *dst) const;
};

class Weights {
public:
    Weights(id<MTLDevice> device, const std::string &file, const std::string &precision);
    Buffer vector(const std::string &name, u32 size) const;
    Linear linear(const std::string &name, u32 in, u32 out, bool bias = true) const;
private:
    struct Entry {
        Buffer buffer;
        std::vector<size_t> shape;
        std::string dtype;
    };
    std::unordered_map<std::string, Entry> index;
    const Entry &entry(const std::string &name) const;
};

enum class Activation : u32 { none = 0, gelu = 2, swiglu = 4 };

struct Metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> commands;
    id<MTLComputeCommandEncoder> encoder;
    Pipeline mv[3], mm[3], mmDirect[3], small[3];
    Pipeline norm, qkv, swiglu, gelu, silu, rope, causal, decode, acoustic, acousticSelect, condition, euler, cls, upsample;
    Buffer zero;
    bool dynamicCaching = false, directMM = false, directLaneOk = false, unretainedCB = false;
    size_t archiveHits = 0;
    double seconds = 0;
    Metal();
    Buffer make(size_t elements) const;
    void begin();
    void finish();
    void linear(const Linear &op, const Buffer &x, const Buffer &out, u32 rows,
                Activation act = Activation::none, u32 refRows = 0) const;
    void acousticQKV(const Linear &q, const Linear &k, const Linear &v, const Buffer &input,
                     const Buffer &outQ, const Buffer &outK, const Buffer &outV, u32 rows) const;
    void activate(Pipeline p, std::initializer_list<Buffer> buffers) const {
        [encoder setComputePipelineState:p];
        unsigned index = 0;
        for (const auto &buf : buffers)
            [encoder setBuffer:buf.object offset:buf.offset atIndex:index++];
    }
    template <class T> void arg(unsigned index, const T &value) const {
        [encoder setBytes:&value length:sizeof(value) atIndex:index];
    }
    void launch(u32 threads, u32 group = 128) const {
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }
    void run(Pipeline p, u32 threads, std::initializer_list<Buffer> buffers) const {
        activate(p, buffers);
        launch(threads);
    }
    void rms(const Buffer &x, const Buffer &weight, const Buffer &out, u32 rows, u32 width,
             const Buffer &delta = {}, u32 stride = 1, u32 select = 0, bool compactDelta = false) const;
};
} // namespace ming
