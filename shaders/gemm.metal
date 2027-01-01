#include "quant.metal"

// Four SIMD groups compute a 32x32 output tile with 16x16 per group.
template<uint Format>
inline void matrix_tile(device const float* x, device const uchar* weights, device const float* bias,
                        device const float* residual, device float* y, constant Dispatch& p,
                        uint2 group, uint tid, uint simd, threadgroup float* left,
                        threadgroup float* right, threadgroup float* output) {
    const uint base_row = group.y * 32, base_col = group.x * 32;
    const uint r = (simd >> 1) * 16, c = (simd & 1) * 16;
    simdgroup_float8x8 accum[4];
    for (uint i=0;i<4;++i) accum[i] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint base=0; base<p.in_width; base+=32) {
        for (uint index=tid;index<1024;index+=128) {
            const uint row=index>>5, k=base+(index&31);
            left[index] = base_row+row<p.rows && k<p.in_width ? x[(base_row+row)*p.in_width+k] : 0.0f;
            right[index] = base_col+row<p.out_width && k<p.in_width ?
                weight_at(weights+p.weight_offset+(base_col+row)*p.weight_stride,k,Format) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k=0;k<32;k+=8) {
            simdgroup_float8x8 a0,a1,b0,b1;
            simdgroup_load(a0,left+r*32+k,32);
            simdgroup_load(a1,left+(r+8)*32+k,32);
            simdgroup_load(b0,right+c*32+k,32,ulong2(0),true);
            simdgroup_load(b1,right+(c+8)*32+k,32,ulong2(0),true);
            simdgroup_multiply_accumulate(accum[0],a0,b0,accum[0]);
            simdgroup_multiply_accumulate(accum[1],a0,b1,accum[1]);
            simdgroup_multiply_accumulate(accum[2],a1,b0,accum[2]);
            simdgroup_multiply_accumulate(accum[3],a1,b1,accum[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(accum[0],output+r*32+c,32);
    simdgroup_store(accum[1],output+r*32+c+8,32);
    simdgroup_store(accum[2],output+(r+8)*32+c,32);
    simdgroup_store(accum[3],output+(r+8)*32+c+8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index=tid;index<1024;index+=128) {
        const uint row=base_row+(index>>5), col=base_col+(index&31);
        if (row<p.rows && col<p.out_width) y[output_index(p,row,col)]=epilogue(output[index],bias,residual,p,row,col);
    }
}
#define GEMM(NAME,FORMAT) \
kernel void NAME(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const float* b [[buffer(2)]], device const float* residual [[buffer(3)]], \
    device float* y [[buffer(4)]], constant Dispatch& p [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float a[1024], weights[1024], out[1024]; \
    matrix_tile<FORMAT>(x,w,b,residual,y,p,group,tid,simd,a,weights,out); \
}
GEMM(gemm_f32,0)
GEMM(gemm_f16,1)
GEMM(gemm_q4_0,2)
GEMM(gemm_q8_0,8)
GEMM(gemm_q3_k,11)
GEMM(gemm_q4_k,12)
#ifdef MIXED_K
GEMM(gemm_q5_k,13)
GEMM(gemm_q6_k,14)
#endif

inline float simd_dot_weight(device const float* x, device const uchar* w,
                             constant Dispatch& p, uint lane) {
    float accum0=0,accum1=0,accum2=0,accum3=0;
    uint k=lane;
    for (;k+96<p.in_width;k+=128) {
        accum0+=x[k]*weight_at(w,k,p.type);
        accum1+=x[k+32]*weight_at(w,k+32,p.type);
        accum2+=x[k+64]*weight_at(w,k+64,p.type);
        accum3+=x[k+96]*weight_at(w,k+96,p.type);
    }
    for (;k<p.in_width;k+=32) accum0+=x[k]*weight_at(w,k,p.type);
    return simd_sum((accum0+accum1)+(accum2+accum3));
}
kernel void gemv(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device const float* residual [[buffer(3)]],
    device float* y [[buffer(4)]], constant Dispatch& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row=group.y,col=group.x*4+simd;
    if (col>=p.out_width) return;
    const float sum=simd_dot_weight(x+row*p.in_width,w+p.weight_offset+col*p.weight_stride,p,lane);
    if (lane==0) y[output_index(p,row,col)]=epilogue(sum,b,residual,p,row,col);
}
kernel void gate_up_swiglu(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    gate[i]=silu(gate[i])*up[i];
}

kernel void gemv_batch(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device const float* residual [[buffer(3)]],
    device float* y [[buffer(4)]], constant Dispatch& p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col=group*4+simd;
    if (col>=p.out_width) return;
    w+=p.weight_offset+col*p.weight_stride;
    float sums[8]={0,0,0,0,0,0,0,0};
    for (uint k=lane;k<p.in_width;k+=32) {
        const float weight=weight_at(w,k,p.type);
        for (uint row=0;row<p.rows;++row) sums[row]+=weight*x[row*p.in_width+k];
    }
    for (uint row=0;row<p.rows;++row) {
        const float dot=simd_sum(sums[row]);
        if (lane==0) y[output_index(p,row,col)]=epilogue(dot,bias,residual,p,row,col);
    }
}
