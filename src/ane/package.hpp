#pragma once
#include "engine.hpp"
#include "model/gguf.hpp"
#include <string_view>

namespace flash {
struct AnePackage {
    std::filesystem::path directory,log;
    std::string status,error;
    bool ready() const {return !directory.empty() && error.empty() && status!="preparing";}
};

AnePackage resolve_ane_package(const RunConfig& config,std::string_view sha,WeightType type,bool replay);
}
