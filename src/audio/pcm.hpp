#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace flash {
class PcmReader {
public:
    explicit PcmReader(const std::filesystem::path& input,bool pcm_only=false,uint32_t max_seconds=UINT32_MAX);
    ~PcmReader();
    bool has_more_than(uint64_t samples) const;
    size_t read(std::span<int16_t> output);
    std::string_view decoder() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
int decode_upload(const std::filesystem::path& input);
}
