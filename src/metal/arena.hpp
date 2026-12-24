#pragma once
#include "device.hpp"
#include <array>
#include <map>
#include <string>

namespace flash {
enum class ArenaUse {state,frontend,subsample,encoder,cross_setup,decode,cross_kv,self_kv,queued_encoder,count};
class Arena {
public:
    Arena(const Device& d,size_t cap,bool unified=false);
    Buffer take(size_t bytes);
    Buffer take_tail(size_t bytes);
    void release_tail() {limit_=capacity();}
    Buffer floats(size_t count) { return take(count*sizeof(float)); }
    size_t mark() const { return used_; }
    void rewind(size_t mark);
    size_t peak() const { return peak_; }
    Buffer storage() const { return storage_; }
    size_t capacity() const { return storage_.bytes; }
    bool unified() const {return unified_;}
    void category(ArenaUse use) {category_=use;}
    void transient_limit(size_t absolute_limit) { transient_limit_=absolute_limit; }
    uint32_t acquire(size_t bytes,ArenaUse use);
    Buffer lease(uint32_t id) const;
    void trim_queue_prefix(uint32_t id,size_t bytes);
    void release(uint32_t id);
    size_t available() const;
    size_t packed_available() const;
    void compact_persistent();
    void reclaim_idle();
    void page_waste(size_t bytes);
    std::string telemetry_json() const;
private:
    struct Allocation {size_t begin,bytes,padding;ArenaUse use;};
    void observe();
    void claim(size_t offset,size_t bytes);
    Buffer storage_;
    size_t limit_,used_=0,peak_=0;
    const bool unified_;
    size_t transient_limit_,persistent_=0,alignment_=0,alignment_peak_=0,page_waste_peak_=0;
    size_t vm_page_=0,reusable_bytes_=0,reusable_peak_=0;
    ArenaUse category_=ArenaUse::state;
    std::vector<Allocation> transient_;
    std::vector<uint8_t> pages_;
    std::map<uint32_t,Allocation> leases_;
    uint32_t next_=1;
    std::array<size_t,size_t(ArenaUse::count)> live_{},category_peak_{};
};
}
