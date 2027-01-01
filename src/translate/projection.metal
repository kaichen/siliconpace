#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    uint m, k, group, packed, n, bits;
    float mul;
    char4 lut;
};

// Each SIMD group computes 8x8. Read TinyTranslate's 8-output panels directly.
// Dot4 interleaves four K values, i8mm interleaves eight.
kernel void project(device const char *x [[buffer(0)]], device const float *sx [[buffer(1)]],
                    device const uchar *w [[buffer(2)]], device const half *sw [[buffer(3)]],
                    device float *y [[buffer(4)]], constant Params &p [[buffer(5)]],
                    uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = (lane/4 & 4) + (lane/2 & 3), col = (lane/4 & 2)*2 + (lane%2)*2;
    uint r = min(tile.y*8+row, p.m-1), c = tile.x*8+col;
    uint width = p.packed ? 8 : 4;
    uint span = width * (8/p.bits);
    uint groups = p.k/p.group;
    bool paired = p.packed && (r|1u) < p.m;
    float2 result = 0;
    for (uint g=0; g<groups; ++g) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float,8,8>(0);
        for (uint h=g*p.group; h<(g+1)*p.group; h+=8) {
            uint a = paired ? (r & ~1u)*p.k + 2*h + (r&1)*8 : r*p.k + h;
            uint b = tile.x*p.k*p.bits + ((h+row)/span)*width*8 + col*width + row%width;
            uint shift = ((h+row)%span)/width*p.bits;
            simdgroup_float8x8 lhs, rhs;
            for (uint i=0; i<2; ++i) {
                lhs.thread_elements()[i] = float(x[a+col+i]);
                uint v = w[b+i*width] >> shift;
                rhs.thread_elements()[i] = p.bits == 4 ? float(int((v&15)^8)-8) : float(p.lut[v&3]);
            }
            simdgroup_multiply_accumulate(acc, lhs, rhs, acc);
        }
        float2 scale = float2(*reinterpret_cast<device const half2 *>(sw+(tile.x*groups+g)*8+col));
        result = fma(float2(acc.thread_elements()[0], acc.thread_elements()[1]),
                     scale * (sx[r*groups+g] * p.mul), result);
    }
    if (tile.y*8+row < p.m)
        *reinterpret_cast<device float2 *>(y+r*p.n+c) = result;
}

// One SIMD group owns 64 values. Match the ARM64 SiLU polynomial and
// nearest-even quantization before the down projection, without a host fence.
kernel void swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                   device char *x [[buffer(2)]], device float *scales [[buffer(3)]],
                   constant Params &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint h = tile.x*64 + lane*2, r = tile.y;
    uint index = r*p.k+h;
    float2 v = *reinterpret_cast<device const float2 *>(gate+index);
    float2 t = clamp(v * -1.4426950408889634f, -126.f, 126.f);
    float2 i = floor(t), f = t-i;
    float2 a = fma(float2(0.001333355f), f, float2(0.009618129f));
    a = fma(a, f, float2(0.05550411f));
    a = fma(a, f, float2(0.2402265f));
    a = fma(a, f, float2(0.6931472f));
    a = fma(a, f, float2(1.f));
    float2 e = as_type<float2>((int2(i)+127)<<23) * a;
    float2 y = (v/(1.f+e)) * *reinterpret_cast<device const float2 *>(up+index);
    float peak = simd_max(max(abs(y.x),abs(y.y)));
    if (!lane) scales[index/64] = peak/127.f;
    uint dst = p.packed && (r|1u) < p.m ? (r & ~1u)*p.k + (h/8)*16 + (r&1)*8 + h%8 : index;
    *reinterpret_cast<device char2 *>(x+dst) = char2(rint(y * (peak > 0 ? 127.f/peak : 0.f)));
}
