#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace flash {
class PcmReader {
public:
    explicit PcmReader(const std::filesystem::path& input,bool pcm_only=false);
    ~PcmReader();
    size_t read(std::span<int16_t> output);
    bool uses_ffmpeg() const;
    std::string ffmpeg_version() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
