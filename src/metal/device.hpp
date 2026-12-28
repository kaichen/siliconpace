#pragma once
#import <Metal/Metal.h>
#include "model/cohere.hpp"

namespace flash {
struct Buffer {
    __strong id<MTLBuffer> object = nil;
    size_t offset = 0;
    size_t bytes = 0;
    Buffer sub(size_t offs, size_t size) const;
    void* contents() const;
};
class Device {
public:
    Device();
    Buffer shared(size_t bytes) const;
    std::string name() const;
    bool dynamic_caching() const;
    __strong id<MTLDevice> gpu;
    __strong id<MTLCommandQueue> queue;
};
class Weights {
public:
    Weights(const Device& device, const Gguf& file);
    Buffer bind(const Tensor* tensor, size_t offset = 0) const;
    Buffer bind(Matrix matrix) const;
    Buffer null() const { return sentinel_; }
    uint64_t resident_bytes() const;
    size_t view_bytes() const { return view_bytes_; }
private:
    struct View { size_t start, end; Buffer buffer; };
    std::vector<View> views_;
    Buffer sentinel_;
    size_t view_bytes_ = 0;
};
}
