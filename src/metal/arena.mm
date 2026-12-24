#include "arena.hpp"
#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
namespace flash {
namespace {
constexpr size_t align_up(size_t size) { return (size+255)&~size_t(255); }
Buffer mapped_arena(const Device& device,size_t capacity) {
    const size_t page=getpagesize(),length=(capacity+page-1)/page*page;
    void* data=mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if (data==MAP_FAILED) throw std::runtime_error("cannot map unified Metal arena");
    id<MTLBuffer> buffer=[device.gpu newBufferWithBytesNoCopy:data length:length options:MTLResourceStorageModeShared
        deallocator:^(void* address,NSUInteger size) {munmap(address,size);}];
    if (!buffer) {munmap(data,length);throw std::runtime_error("cannot bind unified Metal arena");}
    return {buffer,0,capacity};
}
}
Arena::Arena(const Device& d,size_t cap,bool unified)
    : storage_(unified ? mapped_arena(d,cap) : d.shared(cap)),limit_(storage_.bytes),unified_(unified),transient_limit_(cap) {
    if (unified) {
        vm_page_=getpagesize();
        pages_.resize((cap+vm_page_-1)/vm_page_);
    }
}
size_t Arena::available() const {
    size_t cap=std::min(limit_,transient_limit_);
    for (const auto& [_,live]:leases_) cap=std::min(cap,live.begin);
    return cap>align_up(used_) ? cap-align_up(used_) : 0;
}
size_t Arena::packed_available() const {
    const auto tail=(capacity()&~size_t(255))-persistent_;
    const auto cap=std::min({limit_,transient_limit_,tail});
    return cap>align_up(used_) ? cap-align_up(used_) : 0;
}
Buffer Arena::take(size_t size) {
    const size_t at=align_up(used_);
    if (size>available()) throw std::runtime_error("Metal scratch arena budget exceeded requesting "+std::to_string(size)+
                                                   " bytes with "+std::to_string(available())+" available");
    if (unified_) {
        claim(at,size);
        transient_.push_back({used_,size,at-used_,category_});
        alignment_+=at-used_;
        live_[size_t(category_)]+=size;
    }
    used_=at+size;
    observe();
    return storage_.sub(at,size);
}
Buffer Arena::take_tail(size_t bytes) {
    if (unified_ || limit_!=capacity() || bytes>limit_)
        throw std::runtime_error("invalid Metal scratch tail allocation");
    const auto at=(limit_-bytes)&~size_t(255);
    if (at<used_) throw std::runtime_error("Metal scratch tail overlaps live allocations");
    limit_=at;
    peak_=std::max(peak_,used_+capacity()-limit_);
    return storage_.sub(at,bytes);
}
void Arena::rewind(size_t mark) {
    if (mark>used_) throw std::runtime_error("invalid arena rewind");
    if (unified_) {
        while (!transient_.empty() && transient_.back().begin>=mark) {
            const auto& a=transient_.back();
            live_[size_t(a.use)]-=a.bytes;
            alignment_-=a.padding;
            transient_.pop_back();
        }
    }
    used_=mark;
}
uint32_t Arena::acquire(size_t bytes,ArenaUse use) {
    if (!unified_ || !bytes || (use!=ArenaUse::cross_kv && use!=ArenaUse::self_kv && use!=ArenaUse::queued_encoder))
        throw std::runtime_error("invalid persistent arena allocation");
    const auto aligned=align_up(bytes);
    std::vector<Allocation> sorted;
    for (const auto& [_,a]:leases_) sorted.push_back(a);
    std::ranges::sort(sorted,std::greater{},&Allocation::begin);
    size_t end=capacity()&~size_t(255);
    auto record=[&] {
        const auto id=next_++;
        claim(end-aligned,bytes);
        leases_.emplace(id,Allocation{end-aligned,bytes,aligned-bytes,use});
        persistent_+=aligned;
        alignment_+=aligned-bytes;
        live_[size_t(use)]+=bytes;
        observe();
        return id;
    };
    for (const auto& a:sorted) {
        const size_t after=a.begin+a.bytes+a.padding;
        if (end-after>=aligned) return record();
        end=a.begin;
    }
    if (end<align_up(used_) || end-align_up(used_)<aligned) throw std::runtime_error("Metal persistent arena credits exhausted");
    return record();
}
Buffer Arena::lease(uint32_t id) const {
    const auto& a=leases_.at(id);
    return storage_.sub(a.begin,a.bytes);
}
void Arena::trim_queue_prefix(uint32_t id,size_t bytes) {
    auto& a=leases_.at(id);
    if (a.use!=ArenaUse::queued_encoder || bytes>=a.bytes || bytes!=align_up(bytes))
        throw std::runtime_error("invalid queued encoder prefix");
    a.begin+=bytes;
    a.bytes-=bytes;
    persistent_-=bytes;
    live_[size_t(a.use)]-=bytes;
}
void Arena::release(uint32_t id) {
    const auto a=leases_.at(id);
    leases_.erase(id);
    persistent_-=a.bytes+a.padding;
    alignment_-=a.padding;
    live_[size_t(a.use)]-=a.bytes;
}
void Arena::compact_persistent() {
    std::vector<Allocation*> sorted;
    for (auto& [_,a]:leases_) sorted.push_back(&a);
    std::ranges::sort(sorted,[](auto* a,auto* b){return a->begin>b->begin;});
    size_t end=capacity()&~size_t(255);
    auto base=static_cast<std::byte*>(storage_.contents());
    for (auto* a:sorted) {
        end-=a->bytes+a->padding;
        if (end!=a->begin) {
            claim(end,a->bytes);
            std::memmove(base+end,base+a->begin,a->bytes);
            a->begin=end;
        }
    }
}
void Arena::claim(size_t offset,size_t size) {
    if (!size) return;
    auto base=static_cast<std::byte*>(storage_.contents());
    const size_t last=(offset+size-1)/vm_page_;
    for (size_t i=offset/vm_page_;i<=last;) {
        if (pages_[i]!=2) {pages_[i++]=1;continue;}
        const auto from=i++;
        while (i<=last && pages_[i]==2) ++i;
        const size_t bytes=(i-from)*vm_page_;
        if (madvise(base+from*vm_page_,bytes,MADV_FREE_REUSE)!=0)
            throw std::runtime_error("cannot restore ownership of reusable arena pages");
        reusable_bytes_-=bytes;
        std::fill(pages_.begin()+from,pages_.begin()+i,1);
    }
}
void Arena::reclaim_idle() {
    if (!unified_) return;
    const size_t low=(used_+vm_page_-1)/vm_page_;
    std::vector<uint8_t> live(pages_.size()-low,0);
    for (const auto& [_,a]:leases_) {
        const auto first=a.begin/vm_page_,last=(a.begin+a.bytes+vm_page_-1)/vm_page_;
        for (size_t i=std::max(low,first);i<last;++i) live[i-low]=1;
    }
    auto base=static_cast<std::byte*>(storage_.contents());
    for (size_t i=low;i<pages_.size();) {
        if (pages_[i]!=1 || live[i-low]) {++i;continue;}
        const auto from=i++;
        while (i<pages_.size() && pages_[i]==1 && !live[i-low]) ++i;
        const size_t bytes=(i-from)*vm_page_;
        // Only whole pages without live activations or KV leave the working set.
        // claim() restores accounting before any CPU or GPU consumer can reuse them.
        if (madvise(base+from*vm_page_,bytes,MADV_FREE_REUSABLE)==0) {
            std::fill(pages_.begin()+from,pages_.begin()+i,2);
            reusable_bytes_+=bytes;
            reusable_peak_=std::max(reusable_peak_,reusable_bytes_);
        }
    }
}
void Arena::page_waste(size_t bytes) { page_waste_peak_=std::max(page_waste_peak_,bytes); }
void Arena::observe() {
    peak_=std::max(peak_,used_+capacity()-limit_+persistent_);
    alignment_peak_=std::max(alignment_peak_,alignment_);
    if (unified_) for (size_t i=0;i<live_.size();++i) category_peak_[i]=std::max(category_peak_[i],live_[i]);
}
std::string Arena::telemetry_json() const {
    constexpr std::array names{"state","frontend","subsample","encoder","cross_setup","decode","cross_kv","self_kv","queued_encoder"};
    std::ostringstream out;
    out<<"{\"budget\":"<<capacity()<<",\"live_peak\":"<<peak_<<",\"alignment_padding_peak\":"<<alignment_peak_
       <<",\"self_last_page_waste_peak\":"<<page_waste_peak_<<",\"reusable_vm_pages_peak_bytes\":"<<reusable_peak_
       <<",\"category_peaks\":{";
    for (size_t i=0;i<names.size();++i) out<<(i ? "," : "")<<'"'<<names[i]<<"\":"<<category_peak_[i];
    out<<"}}";
    return out.str();
}
}
