#include "app_paths.hpp"
#include "counters.hpp"
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <libproc.h>
#include <unistd.h>
#include <stdexcept>
#include <sstream>
#include "output/writers.hpp"
#include <sys/resource.h>
#include <vector>

namespace flash {
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void Memory::sample() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t size=TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&size)==KERN_SUCCESS)
        peak_sampled=std::max<uint64_t>(peak_sampled,vm.phys_footprint);
    struct rusage usage{};
    if (!getrusage(RUSAGE_SELF,&usage)) peak_rss=uint64_t(usage.ru_maxrss);
    struct rusage_info_v4 footprint{};
    if (!proc_pid_rusage(getpid(),RUSAGE_INFO_V4,reinterpret_cast<rusage_info_t*>(&footprint)))
        peak_footprint=footprint.ri_lifetime_max_phys_footprint;
}
thread_local Counters* Counters::current=nullptr;
Counters::Counters(bool enabled,bool family_diagnostics) : previous_(current),family_diagnostics_(family_diagnostics) {
    current=enabled ? this : nullptr;
}
Counters::~Counters() { current=previous_; }
void Counters::dispatch(std::string_view kernel,uint64_t groups,uint64_t threads) {
    auto record=kernels_.find(kernel);
    if (record==kernels_.end()) record=kernels_.try_emplace(std::string(kernel)).first;
    for (auto* entry : {&stages_[stage_],&record->second}) {
        ++entry->dispatches;
        entry->threads+=threads;
        entry->threadgroups+=groups;
    }
}
void Counters::commit() { ++stages_[stage_].command_buffers; }
void Counters::wave(uint32_t slots,uint32_t issued,uint32_t useful,uint32_t active) {
    auto& entry=stages_[stage_];
    ++entry.waves;
    entry.active_slots+=active;
    entry.issued_rows+=uint64_t(slots)*issued;
    entry.useful_rows+=useful;
    entry.padded_rows+=uint64_t(slots)*issued-useful;
}
void Counters::residency(std::string_view stage,uint64_t weight_bytes) {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t size=TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&size)!=KERN_SUCCESS) return;
    samples_.push_back({std::string(stage),weight_bytes,vm.phys_footprint,vm.resident_size});
}
bool Counters::capture(std::string_view window) {
    return family_diagnostics_ && !window.empty() && family_timings_.try_emplace(std::string(window)).second;
}
void Counters::family_time(std::string_view window,std::string_view family,double gpu_ms,uint64_t dispatches) {
    auto& entry=family_timings_.at(std::string(window))[std::string(family)];
    entry.gpu_ms+=gpu_ms;
    entry.dispatches+=dispatches;
    ++entry.command_buffers;
}
std::string Counters::json() const {
    std::ostringstream s;
    auto stats=[&](const auto& entries) {
        s<<'{';bool first=true;
        for (const auto& [name,value]:entries) {
            s<<(first?"":",")<<json_string(name)<<":{\"dispatches\":"<<value.dispatches
             <<",\"threadgroups\":"<<value.threadgroups<<",\"threads\":"<<value.threads
             <<",\"command_buffers\":"<<value.command_buffers<<",\"issued_rows\":"<<value.issued_rows
             <<",\"useful_rows\":"<<value.useful_rows<<",\"padded_rows\":"<<value.padded_rows
             <<",\"active_slot_samples\":"<<value.active_slots<<",\"waves\":"<<value.waves<<'}';
            first=false;
        }
        s<<'}';
    };
    s<<"{\"stages\":";stats(stages_);s<<",\"kernels\":";stats(kernels_);
    s<<",\"residency_samples\":[";
    bool first=true;
    for(const auto& v:samples_) {
        s<<(first?"":",")<<"{\"stage\":"<<json_string(v.stage)
         <<",\"resident_weight_bytes\":"<<v.resident_weight_bytes
         <<",\"process_footprint\":"<<v.process_footprint<<",\"rss\":"<<v.rss<<'}';
        first=false;
    }
    s<<']';
    if (family_diagnostics_) {
        s<<",\"gpu_family_timing\":{\"method\":\"isolated_command_buffers_with_live_dependencies\",\"windows\":{";
        bool first_window=true;
        for (const auto& [window,families]:family_timings_) {
            s<<(first_window?"":",")<<json_string(window)<<": {";
            first_window=false;
            bool first_family=true;
            for (const auto& [family,t]:families) {
                s<<(first_family?"":",")<<json_string(family)<<":{\"gpu_ms\":"<<t.gpu_ms
                 <<",\"dispatches\":"<<t.dispatches<<",\"command_buffers\":"<<t.command_buffers<<'}';
                first_family=false;
            }
            s<<'}';
        }
        s<<"}}";
    }
    s<<'}';
    return s.str();
}
Digest::Digest() : state_(new CC_SHA256_CTX) {CC_SHA256_Init(static_cast<CC_SHA256_CTX*>(state_));}
Digest::~Digest() {delete static_cast<CC_SHA256_CTX*>(state_);}
void Digest::append(const void* bytes,size_t n) {
    const auto* data=static_cast<const std::byte*>(bytes);
    while (n) {
        const CC_LONG count=CC_LONG(std::min(n,size_t(UINT32_MAX)));
        CC_SHA256_Update(static_cast<CC_SHA256_CTX*>(state_),data,count);
        data+=count;n-=count;
    }
}
std::string Digest::finish() {
    CC_SHA256_CTX copy=*static_cast<CC_SHA256_CTX*>(state_);
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(bytes,&copy);
    constexpr char hex[]="0123456789abcdef";
    std::string text;
    for (auto value:bytes) { text+=hex[value>>4];text+=hex[value&15]; }
    return text;
}
namespace {
struct OpenFile {
    int fd;
    ~OpenFile() { if (fd>=0) close(fd); }
};
std::string identity(int fd) {
    struct stat info{};
    if (fstat(fd,&info)<0) throw std::runtime_error("cannot stat file for digest");
    std::ostringstream key;
    key<<info.st_dev<<':'<<info.st_ino<<':'<<info.st_size
       <<':'<<info.st_mtimespec.tv_sec<<'.'<<info.st_mtimespec.tv_nsec
       <<':'<<info.st_ctimespec.tv_sec<<'.'<<info.st_ctimespec.tv_nsec;
    return key.str();
}
NSDictionary* digest_entries(NSString* path) {
    NSData* data=[NSData dataWithContentsOfFile:path];
    id contents=data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr] : nil;
    return [contents isKindOfClass:NSDictionary.class] ? contents : @{};
}
}
FileDigest sha256_file(const std::filesystem::path& file,bool verify) {
    OpenFile input{open(file.c_str(),O_RDONLY|O_CLOEXEC)};
    if (input.fd<0) throw std::runtime_error("cannot hash file "+file.string());
    const auto identity_key=identity(input.fd);
    NSString* key=[NSString stringWithUTF8String:identity_key.c_str()];
    const auto dir=app_cache(NSHomeDirectory().UTF8String);
    NSString* path=[NSString stringWithUTF8String:(dir/"digests.json").c_str()];
    if (!verify) {
        id cached=digest_entries(path)[key];
        if ([cached isKindOfClass:NSString.class]) {
            const std::string value=[cached UTF8String];
            if (value.size()==64 && value.find_first_not_of("0123456789abcdef")==std::string::npos &&
                identity_key==identity(input.fd)) return {value,true};
        }
    }
    std::vector<char> buffer(262144);
    Digest digest;
    for (;;) {
        const auto count=read(input.fd,buffer.data(),buffer.size());
        if (count<0 && errno==EINTR) continue;
        if (count<0) throw std::runtime_error("cannot hash file "+file.string());
        if (!count) break;
        digest.append(buffer.data(),size_t(count));
    }
    if (identity_key!=identity(input.fd)) throw std::runtime_error("file changed during hashing: "+file.string());
    auto value=digest.finish();
    std::error_code error;
    std::filesystem::create_directories(dir,error);
    if (!error) {
        OpenFile lock{open((dir/"digests.lock").c_str(),O_CREAT|O_RDWR|O_CLOEXEC,0600)};
        if (lock.fd>=0 && flock(lock.fd,LOCK_EX)==0) {
            NSMutableDictionary* entries=[digest_entries(path) mutableCopy];
            entries[key]=[NSString stringWithUTF8String:value.c_str()];
            NSData* data=[NSJSONSerialization dataWithJSONObject:entries options:NSJSONWritingSortedKeys error:nullptr];
            [data writeToFile:path atomically:YES];
        }
    }
    return {std::move(value),false};
}
FileDigest executable_sha256(bool verify) {
    uint32_t bytes=0;
    char dummy=0;
    _NSGetExecutablePath(&dummy,&bytes);
    std::vector<char> path(bytes);
    if (_NSGetExecutablePath(path.data(),&bytes)!=0)
        throw std::runtime_error("cannot identify running executable");
    return sha256_file(path.data(),verify);
}
std::string os_version() {return NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String;}
}
