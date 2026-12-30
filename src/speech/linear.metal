#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct ming_linear_params { uint M, N, K, flags, shift, refM; };

#define MING_LINEAR_ARGS \
    device const bfloat *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device const bfloat *scales [[buffer(2)]], device const bfloat *offsets [[buffer(3)]], \
    device const bfloat *bias [[buffer(4)]], device bfloat *y [[buffer(5)]], \
    constant ming_linear_params &p [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

inline bfloat ming_gelu_bf(bfloat xb) {
    float v = float(xb);
    float t = clamp(v, -10.0f, 10.0f);
    return bfloat(0.5f * v * (1.0f + tanh(0.79788456f * (t + 0.044715f * t * t * t))));
}

inline bfloat ming_linear_result(float v, device const bfloat *bias, uint n, uint flags) {
    bfloat rounded = bfloat(v);
    bfloat out = (flags & 1) ? bfloat(float(rounded) + float(bias[n])) : rounded;
    return (flags & 2) ? ming_gelu_bf(out) : out;
}

inline void ming_linear_store(device bfloat *y, uint idx, float v, device const bfloat *bias,
                              uint n, uint flags) {
    bfloat out = ming_linear_result(v, bias, n, flags);
    if (flags & 4) {
        float g = float(y[idx]);
        out = bfloat((g / (1.0f + exp(-g))) * float(out));
    }
    y[idx] = out;
}

// MLX packs consecutive values from the least significant bits of a uint32.
template<uint Bits>
inline float4 ming_weight4(device const uchar *w, device const bfloat *scales,
                           device const bfloat *offsets, uint i) {
    if (Bits == 16)
        return float4(*reinterpret_cast<device const packed_bfloat4 *>(w + i*2));
    float4 q;
    if (Bits == 8) {
        q = float4(*reinterpret_cast<device const packed_uchar4 *>(w+i));
    } else {
        ushort v = ushort(w[i/2]) | (ushort(w[i/2+1]) << 8);
        q = float4((ushort4(v) >> ushort4(0,4,8,12)) & 15);
    }
    return q * float(scales[i/64]) + float(offsets[i/64]);
}

// Reproduce the reference QMV/QMM transition for Ming's projection sizes.
// The larger matrix path rounds unpacked weights to BF16 before the dot product.
inline bool ming_round_weight(constant ming_linear_params &p) {
    return p.refM > (max(p.N, p.K) >= 4096 ? 16 : 13);
}

template<uint Bits>
inline float4 ming_matrix_weight(float4 value, constant ming_linear_params &p) {
    return Bits != 16 && ming_round_weight(p) ? float4(bfloat4(value)) : value;
}

// Each output channel shares its reduction across four SIMD groups.
template<uint Bits>
kernel void ming_mv(MING_LINEAR_ARGS) {
    w += p.shift;
    threadgroup float partial[4];
    const uint n = tile.x;
    if (n >= p.N) return;
    device const bfloat *row = x + tile.y*p.K;
    float acc = 0;
    if (p.K % 4 == 0) {
        for (uint k = (lane+sg*32)*4; k < p.K; k += 512) {
            float4 a = float4(*reinterpret_cast<device const packed_bfloat4 *>(row+k));
            acc += dot(a, ming_weight4<Bits>(w, scales, offsets, n*p.K+k));
        }
    } else if (Bits == 16) {
        auto weights = reinterpret_cast<device const bfloat *>(w);
        for (uint k = lane + sg*32; k < p.K; k += 128)
            acc += float(row[k])*float(weights[n*p.K+k]);
    }
    acc = simd_sum(acc);
    if (!lane) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane)
        ming_linear_store(y, tile.y*p.N+n, (partial[0]+partial[1])+(partial[2]+partial[3]), bias, n, p.flags);
}

// Stage a 32x32 tile of each operand. Four SIMD groups each accumulate
// a 16x16 quadrant and reuse the same dequantized weights across all rows.
template<uint Bits>
kernel void ming_mm(MING_LINEAR_ARGS) {
    w += p.shift;
    threadgroup float a[32*32], b[32*32];
    const uint tid = sg*32+lane, m = tile.y*32, n = tile.x*32;
    const uint r = (sg/2)*16, c = (sg%2)*16;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0; i<2; ++i)
        for (uint j=0; j<2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0);
    for (uint k=0; k<p.K; k+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u=tid; u<256; u+=128) {
            uint row = u/8, col = (u%8)*4, h = k+col;
            float4 av=0, bv=0;
            if (p.K%4 == 0 && h < p.K) {
                if (m+row < p.M)
                    av = float4(*reinterpret_cast<device const packed_bfloat4 *>(x+(m+row)*p.K+h));
                if (n+row < p.N)
                    bv = ming_matrix_weight<Bits>(ming_weight4<Bits>(w, scales, offsets, (n+row)*p.K+h), p);
            } else if (Bits == 16) {
                auto weights = reinterpret_cast<device const bfloat *>(w);
                for (uint i=0; i<4 && h+i<p.K; ++i) {
                    if (m+row < p.M) av[i] = float(x[(m+row)*p.K+h+i]);
                    if (n+row < p.N) bv[i] = float(weights[(n+row)*p.K+h+i]);
                }
            }
            *reinterpret_cast<threadgroup float4 *>(a+u*4) = av;
            *reinterpret_cast<threadgroup float4 *>(b+u*4) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint h=0; h<32; h+=8) {
            simdgroup_float8x8 lhs[2], rhs[2];
            for (uint i=0; i<2; ++i) {
                simdgroup_load(lhs[i], a+(r+i*8)*32+h, 32);
                simdgroup_load(rhs[i], b+(c+i*8)*32+h, 32, ulong2(0), true);
            }
            for (uint i=0; i<2; ++i)
                for (uint j=0; j<2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=0; i<2; ++i)
        for (uint j=0; j<2; ++j)
            simdgroup_store(acc[i][j], a+(r+i*8)*32+c+j*8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=sg; i<32 && m+i<p.M; i+=4) {
        if (n+lane < p.N)
            ming_linear_store(y, (m+i)*p.N+n+lane, a[i*32+lane], bias, n+lane, p.flags);
    }
}

// Direct register-fed 32x32 matrix tile: avoids threadgroup operand staging
// and K-loop barriers on dynamic-caching GPUs.
template<uint Bits>
kernel void ming_mm_direct(MING_LINEAR_ARGS) {
    w += p.shift;
    const uint m = tile.y*32, n = tile.x*32;
    const uint r = (sg/2)*16, c = (sg%2)*16;
    const uint row = (lane/4 & 4) + (lane/2 & 3), col = (lane/4 & 2)*2 + (lane%2)*2;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0; i<2; ++i)
        for (uint j=0; j<2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0);
    const bool round = Bits != 16 && ming_round_weight(p);
    const uint mr0 = min(m+r+row, p.M-1), mr1 = min(m+r+8+row, p.M-1);
    const uint nc0 = min(n+c+col, p.N-1), nc0b = min(n+c+col+1, p.N-1);
    const uint nc1 = min(n+c+8+col, p.N-1), nc1b = min(n+c+8+col+1, p.N-1);
    for (uint k=0; k<p.K; k+=32) {
        float2 s0, z0, s1, z1;
        if constexpr (Bits != 16) {
            uint g0 = (nc0*p.K+k)/64, g0b = (nc0b*p.K+k)/64;
            uint g1 = (nc1*p.K+k)/64, g1b = (nc1b*p.K+k)/64;
            s0 = float2(scales[g0], scales[g0b]); z0 = float2(offsets[g0], offsets[g0b]);
            s1 = float2(scales[g1], scales[g1b]); z1 = float2(offsets[g1], offsets[g1b]);
        }
        #pragma unroll
        for (uint h=0; h<32; h+=8) {
            simdgroup_float8x8 lhs[2], rhs[2];
            float2 a0 = float2(*reinterpret_cast<device const bfloat2 *>(x+mr0*p.K+k+h+col));
            float2 a1 = float2(*reinterpret_cast<device const bfloat2 *>(x+mr1*p.K+k+h+col));
            lhs[0].thread_elements()[0] = a0[0]; lhs[0].thread_elements()[1] = a0[1];
            lhs[1].thread_elements()[0] = a1[0]; lhs[1].thread_elements()[1] = a1[1];
            const uint kh = k+h+row;
            if constexpr (Bits == 16) {
                auto wb = reinterpret_cast<device const bfloat *>(w);
                rhs[0].thread_elements()[0] = float(wb[nc0*p.K+kh]);
                rhs[0].thread_elements()[1] = float(wb[nc0b*p.K+kh]);
                rhs[1].thread_elements()[0] = float(wb[nc1*p.K+kh]);
                rhs[1].thread_elements()[1] = float(wb[nc1b*p.K+kh]);
            } else if constexpr (Bits == 8) {
                float2 w0 = float2(w[nc0*p.K+kh], w[nc0b*p.K+kh]) * s0 + z0;
                float2 w1 = float2(w[nc1*p.K+kh], w[nc1b*p.K+kh]) * s1 + z1;
                if (round) { w0 = float2(bfloat2(w0)); w1 = float2(bfloat2(w1)); }
                rhs[0].thread_elements()[0] = w0[0]; rhs[0].thread_elements()[1] = w0[1];
                rhs[1].thread_elements()[0] = w1[0]; rhs[1].thread_elements()[1] = w1[1];
            } else {
                const uint sh = (kh & 1) * 4;
                float2 q0 = float2((w[(nc0*p.K+kh)/2] >> sh) & 15, (w[(nc0b*p.K+kh)/2] >> sh) & 15);
                float2 q1 = float2((w[(nc1*p.K+kh)/2] >> sh) & 15, (w[(nc1b*p.K+kh)/2] >> sh) & 15);
                float2 w0 = q0 * s0 + z0, w1 = q1 * s1 + z1;
                if (round) { w0 = float2(bfloat2(w0)); w1 = float2(bfloat2(w1)); }
                rhs[0].thread_elements()[0] = w0[0]; rhs[0].thread_elements()[1] = w0[1];
                rhs[1].thread_elements()[0] = w1[0]; rhs[1].thread_elements()[1] = w1[1];
            }
            #pragma unroll
            for (uint i=0; i<2; ++i)
                #pragma unroll
                for (uint j=0; j<2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
    }
    #pragma unroll
    for (uint i=0; i<2; ++i) {
        const uint rr = m+r+i*8+row;
        if (rr < p.M) {
            #pragma unroll
            for (uint j=0; j<2; ++j) {
                const uint cc = n+c+j*8+col;
                if (cc < p.N) ming_linear_store(y, rr*p.N+cc, acc[i][j].thread_elements()[0], bias, cc, p.flags);
                if (cc+1 < p.N) ming_linear_store(y, rr*p.N+cc+1, acc[i][j].thread_elements()[1], bias, cc+1, p.flags);
            }
        }
    }
}

// Short DiT sequences have too few output tiles to fill the GPU.
// Split the reduction four ways and feed each lane's weight pair directly
// from L1-cached device memory, eliminating K-loop staging and barriers.
template<uint Bits, uint Blocks, bool Round>
inline void ming_small_impl(device const bfloat *x, device const uchar *w,
                            device const bfloat *scales, device const bfloat *offsets,
                            device const bfloat *bias, device bfloat *y,
                            constant ming_linear_params &p, uint n, uint sg, uint lane,
                            threadgroup float *scratch) {
    simdgroup_float8x8 acc[Blocks];
    for (uint i=0; i<Blocks; ++i) acc[i] = make_filled_simdgroup_matrix<float,8,8>(0);
    // Apple SIMD matrix lane owns two consecutive columns in one 8x8 row.
    const uint row = (lane/4 & 4) + (lane/2 & 3), col = (lane/4 & 2)*2 + (lane%2)*2;
    threadgroup float *stage = scratch + sg*256;
    for (uint k=sg*32; k<p.K; k+=128) {
        uint base = (n+col)*p.K+k;
        float2 scale, offset;
        if constexpr (Bits != 16) {
            // Each lane owns two output columns. Reuse both affine factors
            // for all four 8x8 fragments of this 32-value slice.
            uint g = base/64;
            scale = float2(scales[g], scales[g+p.K/64]);
            offset = float2(offsets[g], offsets[g+p.K/64]);
        }
        #pragma unroll
        for (uint h=0; h<32; h+=8) {
            simdgroup_float8x8 rhs;
            if constexpr (Bits == 16) {
                auto wb = reinterpret_cast<device const bfloat *>(w);
                rhs.thread_elements()[0] = float(wb[base+h+row]);
                rhs.thread_elements()[1] = float(wb[base+p.K+h+row]);
            } else if constexpr (Bits == 8) {
                float2 q = float2(w[base+h+row], w[base+p.K+h+row]);
                float2 weight = q*scale+offset;
                if (Round) weight = float2(bfloat2(weight));
                rhs.thread_elements()[0] = weight[0];
                rhs.thread_elements()[1] = weight[1];
            } else {
                const uint idx = h+row, sh = (idx & 1) * 4;
                float2 q = float2((w[(base+idx)/2] >> sh) & 15, (w[(base+p.K+idx)/2] >> sh) & 15);
                float2 weight = q*scale+offset;
                if (Round) weight = float2(bfloat2(weight));
                rhs.thread_elements()[0] = weight[0];
                rhs.thread_elements()[1] = weight[1];
            }
            #pragma unroll
            for (uint i=0; i<Blocks; ++i) {
                auto v = x+min(row+i*8,p.M-1)*p.K+k+h+col;
                simdgroup_float8x8 lhs;
                float2 pair = float2(*reinterpret_cast<device const bfloat2 *>(v));
                lhs.thread_elements()[0] = pair[0];
                lhs.thread_elements()[1] = pair[1];
                simdgroup_multiply_accumulate(acc[i], lhs, rhs, acc[i]);
            }
        }
    }
    for (uint i=0; i<Blocks; ++i)
        simdgroup_store(acc[i], stage+i*64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=sg*32+lane; i<p.M*8; i+=128) {
        float sum = (scratch[i]+scratch[i+256])+(scratch[i+512]+scratch[i+768]);
        ming_linear_store(y, (i/8)*p.N+n+i%8, sum, bias, n+i%8, p.flags);
    }
}

template<uint Bits>
inline void ming_short_mm(device const bfloat *x, device const uchar *w, device const bfloat *scales,
                           device const bfloat *offsets, device const bfloat *bias, device bfloat *y,
                           constant ming_linear_params &p, uint group, uint sg, uint lane,
                           threadgroup float *scratch) {
    #define MING_SMALL_CALL(B,R) ming_small_impl<Bits,B,R>(x,w,scales,offsets,bias,y,p,group*8,sg,lane,scratch)
    // Keep BF16 rounding consistent with the unpruned sequence batch (p.refM)
    // so last-layer single-token pruning does not flip the 14..16-row crossover.
    const bool round = Bits != 16 && ming_round_weight(p);
    if (p.M <= 8) {
        if (round) MING_SMALL_CALL(1,true);
        else MING_SMALL_CALL(1,false);
    } else if (p.M <= 16) {
        if (round) MING_SMALL_CALL(2,true);
        else MING_SMALL_CALL(2,false);
    } else {
        if (round) MING_SMALL_CALL(3,true);
        else MING_SMALL_CALL(3,false);
    }
    #undef MING_SMALL_CALL
}

// All three projections read the same acoustic input. One launch uses the
// original mapped matrices, including odd byte offsets in the Q8 checkpoint.
kernel void ming_qkv(device const bfloat *x [[buffer(0)]],
                      device const uchar *wq [[buffer(1)]], device const bfloat *sq [[buffer(2)]],
                      device const bfloat *zq [[buffer(3)]], device const bfloat *bq [[buffer(4)]],
                      device bfloat *q [[buffer(5)]],
                      device const uchar *wk [[buffer(6)]], device const bfloat *sk [[buffer(7)]],
                      device const bfloat *zk [[buffer(8)]], device const bfloat *bk [[buffer(9)]],
                      device bfloat *k [[buffer(10)]],
                      device const uchar *wv [[buffer(11)]], device const bfloat *sv [[buffer(12)]],
                      device const bfloat *zv [[buffer(13)]], device const bfloat *bv [[buffer(14)]],
                      device bfloat *v [[buffer(15)]],
                      constant ming_linear_params &p [[buffer(16)]],
                      uint2 tile [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4*256];
    uint i = tile.y;
    ming_short_mm<8>(x, (i==0 ? wq : i==1 ? wk : wv) + p.shift,
                     i==0 ? sq : i==1 ? sk : sv, i==0 ? zq : i==1 ? zk : zv,
                     i==0 ? bq : i==1 ? bk : bv, i==0 ? q : i==1 ? k : v,
                     p,tile.x,sg,lane,scratch);
}

// 2..24 rows, N divisible by 8 and K divisible by 32.
template<uint Bits>
kernel void ming_small(MING_LINEAR_ARGS) {
    w += p.shift;
    threadgroup float scratch[4*256];
    ming_short_mm<Bits>(x,w,scales,offsets,bias,y,p,tile.x,sg,lane,scratch);
}

#define MING_LINEAR_INSTANCE(NAME, BITS, FORMAT) \
    template [[host_name(#NAME "_" #FORMAT)]] kernel void NAME<BITS>(MING_LINEAR_ARGS);
MING_LINEAR_INSTANCE(ming_mv, 4, q4)
MING_LINEAR_INSTANCE(ming_mv, 8, q8)
MING_LINEAR_INSTANCE(ming_mv, 16, bf16)
MING_LINEAR_INSTANCE(ming_mm, 4, q4)
MING_LINEAR_INSTANCE(ming_mm, 8, q8)
MING_LINEAR_INSTANCE(ming_mm, 16, bf16)
MING_LINEAR_INSTANCE(ming_mm_direct, 4, q4)
MING_LINEAR_INSTANCE(ming_mm_direct, 8, q8)
MING_LINEAR_INSTANCE(ming_mm_direct, 16, bf16)
MING_LINEAR_INSTANCE(ming_small, 4, q4)
MING_LINEAR_INSTANCE(ming_small, 8, q8)
MING_LINEAR_INSTANCE(ming_small, 16, bf16)
#undef MING_LINEAR_INSTANCE
#undef MING_LINEAR_ARGS
