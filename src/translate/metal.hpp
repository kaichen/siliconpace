#pragma once
#include <cstdint>
#include <cstddef>

bool enable_metal();
void reset_weights();
extern "C" bool pt_gpu();
extern "C" void pt_tick();
extern uint64_t projections;
extern double gpu_seconds;
extern bool use_gpu;

struct Projection {
    const uint8_t *weights;
    const uint16_t *scales;
    float *output;
    uint32_t n, bits;
    float mul;
    int8_t lut[4];
};
extern "C" bool pt_project(const Projection *jobs, size_t count, const int8_t *q, const float *sa,
                           uint32_t m, uint32_t k, uint32_t group, bool packed);
