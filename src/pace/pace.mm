#include "pace/pressure.hpp"
#import <AppKit/AppKit.h>
#include <array>
#include <chrono>
#include <dlfcn.h>
#include <libproc.h>
#include <mach/mach_time.h>
#include <new>
#include <unistd.h>

namespace {
using Clock=std::chrono::steady_clock;
using Dict=CFDictionaryRef;
using Mutable=CFMutableDictionaryRef;
enum Counter {energy,total,cpu,gpu,ane,count};
struct Snapshot {
    std::array<int64_t,count> value{};
    std::array<int,count> seen{};
    pid_t front=0;
    int64_t process_ticks=-1,front_ticks=-1;
    Clock::time_point time;
};

int64_t ticks(pid_t pid) {
    struct rusage_info_v2 info{};
    if (pid<=0 || proc_pid_rusage(pid,RUSAGE_INFO_V2,(rusage_info_t*)&info)!=0) return -1;
    return info.ri_user_time+info.ri_system_time;
}

// Optional IOReport channels. Filter labels and units once, before subscription.
class Counters {
    void* library_=dlopen("/usr/lib/libIOReport.dylib",RTLD_LOCAL|RTLD_LAZY);
    Mutable channels_=nullptr;
    CFTypeRef subscription_=nullptr;
    NSDictionary<NSString*,NSNumber*>* indices_=nil;
    CFStringRef (*name_)(Dict)=nullptr;
    Dict (*sample_)(CFTypeRef,Mutable,CFTypeRef)=nullptr;
    int64_t (*value_)(Dict,int)=nullptr;
    template<class T> T symbol(const char* name) const {
        return reinterpret_cast<T>(dlsym(library_,name));
    }
    static int index(NSString* name,NSString* unit) {
        if ([unit isEqualToString:@"nJ"] && [name isEqualToString:@"GPU Energy"]) return energy;
        if (![unit isEqualToString:@"B"]) return -1;
        if ([name isEqualToString:@"DCS RD"] || [name isEqualToString:@"DCS WR"]) return total;
        if (![name hasSuffix:@" DCS RD"] && ![name hasSuffix:@" DCS WR"]) return -1;
        if ([name containsString:@"CPU"]) return cpu;
        if ([name containsString:@"GFX "]) return gpu;
        if ([name containsString:@"ANE "]) return ane;
        return -1;
    }
public:
    Counters() {
        if (!library_) return;
        const auto copy=symbol<Mutable(*)(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t)>("IOReportCopyChannelsInGroup");
        const auto merge=symbol<void(*)(Mutable,Dict,CFTypeRef)>("IOReportMergeChannels");
        const auto create=symbol<CFTypeRef(*)(void*,Mutable,Mutable*,uint64_t,CFTypeRef)>("IOReportCreateSubscription");
        const auto unit=symbol<CFStringRef(*)(Dict)>("IOReportChannelGetUnitLabel");
        const auto format=symbol<int(*)(Dict)>("IOReportChannelGetFormat");
        name_=symbol<decltype(name_)>("IOReportChannelGetChannelName");
        sample_=symbol<decltype(sample_)>("IOReportCreateSamples");
        value_=symbol<decltype(value_)>("IOReportSimpleGetIntegerValue");
        if (!copy || !create || !name_ || !unit || !format || !sample_ || !value_) return;
        channels_=copy(CFSTR("Energy Model"),nullptr,0,0,0);
        auto dcs=copy(CFSTR("AMC Stats"),CFSTR("Perf Counters"),0,0,0);
        if (!channels_) channels_=dcs;
        else if (dcs) {
            if (merge) merge(channels_,dcs,nullptr);
            CFRelease(dcs);
        }
        if (!channels_) return;
        NSMutableDictionary* channels=(__bridge NSMutableDictionary*)channels_;
        auto selected=[NSMutableArray array];
        auto indices=[NSMutableDictionary dictionary];
        for (NSDictionary* item in channels[@"IOReportChannels"]) {
            const auto channel=(__bridge Dict)item;
            if (format(channel)!=1) continue;
            NSString* key=(__bridge NSString*)name_(channel);
            const int i=index(key,(__bridge NSString*)unit(channel));
            if (i<0) continue;
            indices[key]=@(i);
            [selected addObject:item];
        }
        if (!selected.count) return;
        channels[@"IOReportChannels"]=selected;
        indices_=indices;
        Mutable actual=nullptr;
        subscription_=create(nullptr,channels_,&actual,0,nullptr);
        if (actual) CFRelease(actual);
    }
    ~Counters() {
        if (subscription_) CFRelease(subscription_);
        if (channels_) CFRelease(channels_);
        if (library_) dlclose(library_);
    }
    Snapshot snapshot() const {
        Snapshot result;
        result.front=NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier;
        if (result.front!=getpid()) result.front_ticks=ticks(result.front);
        result.process_ticks=ticks(getpid());
        result.time=Clock::now();
        if (!subscription_) return result;
        NSDictionary* data=CFBridgingRelease(sample_(subscription_,channels_,nullptr));
        for (NSDictionary* item in data[@"IOReportChannels"]) {
            const auto channel=(__bridge Dict)item;
            NSString* key=(__bridge NSString*)name_(channel);
            NSNumber* idx=key ? indices_[key] : nil;
            if (!idx) continue;
            const auto value=value_(channel,0);
            if (value<0) continue;
            result.value[idx.intValue]+=value;
            ++result.seen[idx.intValue];
        }
        return result;
    }
};
}

struct sp_pace_meter {
    Counters counters;
    Snapshot last=counters.snapshot();
    siliconpace::Pressure pressure;
    mach_timebase_info_data_t scale{};
    sp_pace_meter() { mach_timebase_info(&scale); }
};

sp_pace_meter* sp_pace_create(void) {
    @autoreleasepool { return new(std::nothrow) sp_pace_meter; }
}
void sp_pace_reset(sp_pace_meter* meter) {
    if (!meter) return;
    @autoreleasepool {
        meter->last=meter->counters.snapshot();
        meter->pressure={};
    }
}
void sp_pace_destroy(sp_pace_meter* meter) {
    @autoreleasepool { delete meter; }
}
int sp_pace_read(sp_pace_meter* meter,double own_gpu_seconds,sp_pace_sample* out) {
    if (!meter || !out || Clock::now()-meter->last.time<std::chrono::milliseconds(100)) return 0;
    @autoreleasepool {
        const auto& a=meter->last;
        const auto b=meter->counters.snapshot();
        const double ns=std::chrono::duration<double,std::nano>(b.time-a.time).count();
        auto rate=[&](Counter i) {
            // nJ/ns = watts, B/ns = GB/s. Never add domain traffic to the totals.
            if (!b.seen[i] || a.seen[i]!=b.seen[i] || b.value[i]<a.value[i]) return -1.;
            return (b.value[i]-a.value[i])/ns;
        };
        auto cores=[&](int64_t before,int64_t after) {
            if (before<0 || after<before) return -1.;
            return (after-before)/ns*meter->scale.numer/meter->scale.denom;
        };
        *out={ns*1e-9,rate(energy),rate(total),rate(cpu),rate(gpu),rate(ane),
              cores(a.process_ticks,b.process_ticks),a.front==b.front ? cores(a.front_ticks,b.front_ticks) : -1.,
              own_gpu_seconds>=0 ? std::min(1.,own_gpu_seconds*1e9/ns) : -1.,
              int32_t(NSProcessInfo.processInfo.thermalState),0};
        out->pressure=meter->pressure.update(*out);
        meter->last=b;
        return 1;
    }
}
double sp_pace_budget(sp_pace_mode mode,uint32_t pressure) {
    if (pressure&SP_PACE_THERMAL) return .5;
    if (mode==SP_PACE_MAX) return 1.;
    if (mode==SP_PACE_ECO) return pressure ? .65 : .8;
    return pressure ? .8 : 1.;
}
