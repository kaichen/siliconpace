#pragma once
#include <cstdlib>
#include <filesystem>
#include <string>

namespace flash {
inline const char* app_env(const char* key) {
    return std::getenv((std::string("PACETRANSCRIBE_")+key).c_str());
}

inline std::filesystem::path app_cache(const std::filesystem::path& home) {
    return home/".cache/siliconpace/pacetranscribe";
}
}
