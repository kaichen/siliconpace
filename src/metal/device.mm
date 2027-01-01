#include "device.hpp"
#include <algorithm>
#include <stdexcept>
#include <unistd.h>
#include <sys/mman.h>

namespace flash {
Buffer Buffer::sub(size_t offs,size_t size) const {
    if (offs>bytes || size>bytes-offs) throw std::runtime_error("Metal view exceeds buffer");
    return {object,offset+offs,size};
}
void* Buffer::contents() const { return static_cast<std::byte*>([object contents])+offset; }
Device::Device() : gpu(MTLCreateSystemDefaultDevice()),queue([gpu newCommandQueue]) {
    if (!gpu || !queue || ![gpu supportsFamily:MTLGPUFamilyApple8])
        throw std::runtime_error("Metal Apple GPU family 8 or later required");
}
Buffer Device::shared(size_t bytes) const {
    id<MTLBuffer> buffer=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) throw std::runtime_error("Metal shared allocation failed: "+std::to_string(bytes));
    return {buffer,0,bytes};
}
std::string Device::name() const { return gpu.name.UTF8String; }
bool Device::dynamic_caching() const { return [gpu supportsFamily:MTLGPUFamilyApple9]; }

Weights::Weights(const Device& device,const Gguf& file) : sentinel_(device.shared(256)) {
    const auto map=file.mapping();
    const size_t page=size_t(getpagesize());
    const size_t limit=device.gpu.maxBufferLength/page*page;
    std::vector<const Tensor*> active;
    for (const auto& [name,t] : file.tensors())
        if (!name.starts_with("ts.") && !name.starts_with("wb.") && !name.starts_with("ctc.")) active.push_back(&t);
    std::ranges::sort(active,{},&Tensor::offset);
    auto up=[&](size_t x){return (x+page-1)/page*page;};
    size_t begin=0, end=0;
    auto publish=[&] {
        if (begin==end) return;
        id<MTLBuffer> view=[device.gpu newBufferWithBytesNoCopy:const_cast<std::byte*>(map->data()+begin)
            length:end-begin options:MTLResourceStorageModeShared
            deallocator:^(void*,NSUInteger){ (void)map->size(); }];
        if (!view) throw std::runtime_error("Metal rejected mmap weight view at "+std::to_string(begin));
        views_.push_back({begin,end,{view,0,end-begin}});
        view_bytes_+=end-begin;
    };
    for (const auto* t : active) {
        const auto next_end=up(t->offset+t->bytes);
        // Drop gaps such as skipped alignment heads instead of mapping them as separate views.
        if (begin==end || next_end-begin>limit || t->offset>=end+page) {
            publish();
            begin=t->offset/page*page;
        }
        end=next_end;
        if (end-begin>limit) throw std::runtime_error("Metal buffer limit for tensor "+std::string(t->name));
    }
    publish();
}
uint64_t Weights::resident_bytes() const {
    const size_t page=size_t(getpagesize());
    uint64_t count=0;
    size_t end=0;
    for (const auto& view:views_) {
        const size_t begin=std::max(end,view.start);
        if (begin>=view.end) continue;
        const size_t len=view.end-begin;
        std::vector<char> status(len/page);
        if (mincore(static_cast<char*>(view.buffer.contents()) + begin-view.start,len,status.data())!=0)
            throw std::runtime_error("mincore failed for model weight view");
        for (const char flag:status) count+=(flag&1)!=0;
        end=view.end;
    }
    return count*page;
}
Buffer Weights::bind(const Tensor* t,size_t off) const {
    if (!t) return sentinel_;
    if (off>=t->bytes) throw std::runtime_error("invalid tensor subview "+std::string(t->name));
    const auto at=t->offset+off;
    for (const auto& view : views_) {
        if (at>=view.start && t->offset+t->bytes<=view.end)
            return view.buffer.sub(at-view.start,t->bytes-off);
    }
    throw std::runtime_error("unbound tensor "+std::string(t->name));
}
Buffer Weights::bind(Matrix m) const {
    return bind(m.tensor,m.first*row_bytes(m.tensor->type,m.tensor->shape[0]));
}
}
