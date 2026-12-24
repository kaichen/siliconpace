#pragma once
#include <array>
#include <chrono>
#include <map>
#include <string_view>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace flash {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start);
struct Memory {
    uint64_t peak_rss=0,peak_footprint=0,peak_sampled=0;
    void sample();
};
struct KernelStats {
    uint64_t dispatches=0, threads=0, threadgroups=0, command_buffers=0;
    uint64_t useful_rows=0, issued_rows=0, padded_rows=0, active_slots=0, waves=0;
};
struct ResidencySample {
    std::string stage;
    uint64_t resident_weight_bytes, process_footprint, rss;
};
struct FamilyTiming {
    double gpu_ms=0;
    uint64_t dispatches=0, command_buffers=0;
};
class Counters {
public:
    static thread_local Counters* current;
    explicit Counters(bool enabled,bool family_diagnostics=false);
    ~Counters();
    Counters(const Counters&)=delete;
    void stage(std::string_view name) { stage_.assign(name); }
    void dispatch(std::string_view kernel,uint64_t groups,uint64_t threads);
    void commit();
    void wave(uint32_t slots,uint32_t issued,uint32_t useful,uint32_t active);
    void residency(std::string_view stage,uint64_t weight_bytes);
    bool capture(std::string_view window);
    void family_time(std::string_view window,std::string_view family,double gpu_ms,uint64_t dispatches);
    std::string json() const;
private:
    Counters* previous_;
    std::string stage_ = "other";
    std::map<std::string,KernelStats,std::less<>> stages_, kernels_;
    std::vector<ResidencySample> samples_;
    bool family_diagnostics_;
    std::map<std::string,std::map<std::string,FamilyTiming,std::less<>>,std::less<>> family_timings_;
};
class Digest {
public:
    Digest();
    ~Digest();
    Digest(const Digest&)=delete;
    Digest& operator=(const Digest&)=delete;
    void append(const void* bytes,size_t count);
    std::string finish();
private:
    void* state_;
};
struct FileDigest { std::string value; bool hit; };
FileDigest sha256_file(const std::filesystem::path& file,bool verify);
std::string os_version();
FileDigest executable_sha256(bool verify);
}
