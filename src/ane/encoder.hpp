#pragma once
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace flash {
struct AnePrediction {
    std::vector<float> rows;
    double predict_ms=0, convert_ms=0;
    uint64_t observed_footprint=0;
    std::chrono::steady_clock::time_point predict_start,predict_end;
    float padded_max=0;
};

class AneEncoder {
public:
    static constexpr uint32_t mel_bucket=3500, row_bucket=438, width=1280;
    static bool has_package(const std::filesystem::path& directory,std::string_view sha,bool managed);
    static void preload(const std::filesystem::path& directory);
    AneEncoder(const std::filesystem::path& directory,std::string_view source_sha256,size_t inflight=1);
    ~AneEncoder();
    AneEncoder(const AneEncoder&)=delete;
    AneEncoder& operator=(const AneEncoder&)=delete;
    AnePrediction predict(std::span<const float> mel,uint32_t frames,bool inspect_padding=false,size_t request=0);
    double load_ms() const;
    uint64_t load_footprint_delta() const;
    static std::string compute_plan_json(const std::filesystem::path& directory);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
