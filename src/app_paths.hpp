#pragma once
#include <cstdlib>
#include <filesystem>
#include <string>

namespace flash {
inline const char* app_env(const char* key) {
    // An explicit empty value can disable caching. Only fall back if unset.
    if (const auto* value=std::getenv((std::string("PACETRANSCRIBE_")+key).c_str())) return value;
    return std::getenv((std::string("FLASHASR_")+key).c_str());
}

inline std::filesystem::path app_cache(const std::filesystem::path& home) {
    const auto current=home/".cache/siliconpace/pacetranscribe";
    const auto previous=home/".cache/flashasr";
    std::error_code error;
    // Core ML specializes models at their final location. Keep those paths intact.
    if (!std::filesystem::exists(current,error) && std::filesystem::is_directory(previous,error))
        return previous;
    return current;
}
}
