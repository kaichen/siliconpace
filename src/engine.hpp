#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace flash {
enum class AneMode {off, concurrent, encoder_only, adaptive};
struct RunConfig {
    std::filesystem::path model,input,output,shader_cache,ane_model_dir="build/coreml/full-q8_0";
    std::string language="auto",mode,source,profile="compact";
    uint32_t enc_batch=8,k_step=8,max_new_tokens=0,nano_arena=0,ane_inflight=1;
    std::optional<uint32_t> dec_batch;
    bool segments=true,bench=false,bench_families=false,verify_hash=false,materialize_logits=false;
    AneMode ane=AneMode::off;
    std::vector<std::string> arguments;
};
void transcribe(const RunConfig& config);
}
