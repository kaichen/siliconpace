#pragma once
#include <CoreFoundation/CoreFoundation.h>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <optional>

namespace flash {
// Optional machine-wide telemetry. Only the Metal submitter calls poll().
class GpuPower {
    using Clock=std::chrono::steady_clock;
    using Dict=CFDictionaryRef;
    using Mutable=CFMutableDictionaryRef;
public:
    GpuPower()=default;
    GpuPower(const GpuPower&)=delete;
    GpuPower& operator=(const GpuPower&)=delete;
    ~GpuPower() {
        if (subscription_) CFRelease(subscription_);
        if (channels_) CFRelease(channels_);
        if (library_) dlclose(library_);
    }

    // Distinguish a skipped poll from a sample with a reset/missing counter.
    bool due(Clock::time_point now) const {return now>=next_;}
    std::optional<double> poll(Clock::time_point now=Clock::now()) {
        if (!due(now)) return {};
        if (!subscription_) {
            if (!subscribe()) {
                next_=Clock::time_point::max();
                return {};
            }
            // Channel discovery can take ~50 ms before the first snapshot.
            now=Clock::now();
        }
        next_=now+std::chrono::milliseconds(100);
        const auto sample=sample_(subscription_,channels_,nullptr);
        const auto list=entries(sample);
        const auto channel=list && CFArrayGetCount(list)==1 ?
            static_cast<Dict>(CFArrayGetValueAtIndex(list,0)) : nullptr;
        const int64_t energy=channel ? value_(channel,0) : -1;
        if (sample) CFRelease(sample);
        const auto previous=energy_;
        const auto elapsed=std::chrono::duration<double,std::nano>(now-last_).count();
        energy_=energy;
        last_=now;
        if (previous<0 || energy<=previous || elapsed<=0) return {};
        return (energy-previous)/elapsed; // nJ / ns
    }
private:
    static CFArrayRef entries(Dict data) {
        const auto list=data ? CFDictionaryGetValue(data,CFSTR("IOReportChannels")) : nullptr;
        return list && CFGetTypeID(list)==CFArrayGetTypeID() ? static_cast<CFArrayRef>(list) : nullptr;
    }
    template<class T> T symbol(const char* name) const {
        return reinterpret_cast<T>(dlsym(library_,name));
    }
    bool subscribe() {
        library_=dlopen("/usr/lib/libIOReport.dylib",RTLD_LOCAL|RTLD_LAZY);
        if (!library_) return false;
        const auto copy=symbol<Mutable(*)(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t)>("IOReportCopyChannelsInGroup");
        const auto create=symbol<CFTypeRef(*)(void*,Mutable,Mutable*,uint64_t,CFTypeRef)>("IOReportCreateSubscription");
        const auto name=symbol<CFStringRef(*)(Dict)>("IOReportChannelGetChannelName");
        const auto unit=symbol<CFStringRef(*)(Dict)>("IOReportChannelGetUnitLabel");
        const auto format=symbol<int(*)(Dict)>("IOReportChannelGetFormat");
        sample_=symbol<decltype(sample_)>("IOReportCreateSamples");
        value_=symbol<decltype(value_)>("IOReportSimpleGetIntegerValue");
        if (!copy || !create || !name || !unit || !format || !sample_ || !value_) return false;
        channels_=copy(CFSTR("Energy Model"),nullptr,0,0,0);
        const auto list=entries(channels_);
        if (!list) return false;
        // Filter once before subscribing. Each subsequent snapshot has one counter.
        for (CFIndex i=0;i<CFArrayGetCount(list);++i) {
            const auto channel=static_cast<Dict>(CFArrayGetValueAtIndex(list,i));
            const auto key=name(channel);
            if (!key || !CFEqual(key,CFSTR("GPU Energy")) || format(channel)!=1) continue;
            const auto label=unit(channel);
            if (!label || !CFEqual(label,CFSTR("nJ"))) continue;
            const void* entry=channel;
            const auto one=CFArrayCreate(nullptr,&entry,1,&kCFTypeArrayCallBacks);
            CFDictionarySetValue(channels_,CFSTR("IOReportChannels"),one);
            CFRelease(one);
            Mutable actual=nullptr;
            subscription_=create(nullptr,channels_,&actual,0,nullptr);
            if (actual) CFRelease(actual);
            return subscription_!=nullptr;
        }
        return false;
    }
    void* library_=nullptr;
    Mutable channels_=nullptr;
    CFTypeRef subscription_=nullptr;
    Dict (*sample_)(CFTypeRef,Mutable,CFTypeRef)=nullptr;
    int64_t (*value_)(Dict,int)=nullptr;
    Clock::time_point last_{},next_{};
    int64_t energy_=-1;
};
}
