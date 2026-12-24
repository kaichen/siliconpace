#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../src/metal/abi.h"
using namespace metal;

inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x * logistic(x); }
inline HeadItem choose_head(HeadItem a,HeadItem b) {
    const uint invalid=a.invalid|b.invalid;
    if (b.score>a.score || (b.score==a.score && b.id<a.id)) a=b;
    a.invalid=invalid;
    return a;
}
inline HeadItem reduce_head(HeadItem item) {
    const float score=simd_max(item.score);
    return {score,simd_min(item.score==score ? item.id : 0xffffffffu),uint(simd_any(item.invalid!=0))};
}
inline uint64_t output_index(constant Dispatch& p,uint row,uint col) {
    if (p.output_freq) {
        const uint channels=p.out_width,frequency=p.output_freq;
        return uint64_t(row/frequency)*channels*frequency+col*frequency+row%frequency;
    }
    return uint64_t(row)*p.out_width+col;
}
inline float epilogue(float x, device const float* bias, device const float* residual,
                      constant Dispatch& p, uint row, uint col) {
    if (p.flags & 1) x += bias[col];
    if (p.flags & 2) x = residual[row * p.out_width + col] + p.scale * x;
    if (p.flags & 4) x = silu(x);
    return x;
}
