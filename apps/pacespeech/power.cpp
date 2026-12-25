// Use the same optional, machine-wide IOReport counter as PaceTranscribe.
#include "ane/gpu_power.hpp"

extern "C" double pacespeech_gpu_watts() noexcept {
    static thread_local flash::GpuPower meter;
    return meter.poll().value_or(0.0);
}
