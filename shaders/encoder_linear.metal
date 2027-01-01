#include "decode_linear.metal"

template<bool Half> struct MatrixOperands;
template<> struct MatrixOperands<false> {using Scalar=float;using Fragment=simdgroup_float8x8;};
template<> struct MatrixOperands<true> {using Scalar=half;using Fragment=simdgroup_half8x8;};

// Input staging and output scattering have disjoint lifetimes. Reusing the
// same storage caps a 64x64 tile at 16 KiB of threadgroup memory.
template<uint Format,uint Rows,uint N,bool Half>
inline void encoder_tile(device const float* input,device const uchar* weights,device const float* bias,
    device const float* residual,device float* y,constant Dispatch& p,uint2 group,uint tid,uint sg,uint lane,
    threadgroup float* scratch) {
    using Scalar=typename MatrixOperands<Half>::Scalar;
    using Fragment=typename MatrixOperands<Half>::Fragment;
    auto left=reinterpret_cast<threadgroup Scalar*>(scratch);
    auto right=left+Rows*32;
    constexpr uint Threads=Rows*N/16;
    const uint mr=group.y*Rows,nr=group.x*N,r=sg/(N/32)*16,c=sg%(N/32)*32;
    simdgroup_float8x8 accum[8];
    for (uint j=0;j<8;++j) accum[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    // Both FP32 down tiles stage 96 vectors of length 32. For 33 to 64 rows, use a 64x32
    // tile so each Q8 weight block is loaded once without converting the activations to half.
    constexpr bool WideQ8=Format==8 && (Rows==32 || N==32) && !Half;
    constexpr uint XThreads=Threads/Rows,WThreads=Threads/N;
    constexpr uint XVec=8/XThreads,WVec=8/WThreads;
    const uint row=tid/XThreads,col=tid/WThreads;
    const auto xrow=input+uint64_t(min(mr+row,p.rows-1))*p.in_width+(tid%XThreads)*XVec*4;
    const auto wrow=weights+p.weight_offset+uint64_t(min(nr+col,p.out_width-1))*p.weight_stride;
    for (uint base=0;base<p.in_width;base+=32) {
        if constexpr (WideQ8) {
            const auto block=wrow+(base/32)*34;
            const float scale=float(*reinterpret_cast<device const half*>(block));
            float4 w[WVec],x[XVec];
            #pragma unroll
            for (uint j=0;j<WVec;++j)
                w[j]=scale*float4(*reinterpret_cast<device const packed_char4*>(block+2+(tid%WThreads)*WVec*4+4*j));
            #pragma unroll
            for (uint j=0;j<XVec;++j)
                x[j]=float4(*reinterpret_cast<device const packed_float4*>(xrow+base+j*4));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto xtile=reinterpret_cast<threadgroup packed_float4*>(left+row*32+(tid%XThreads)*XVec*4);
            auto ytile=reinterpret_cast<threadgroup packed_float4*>(right+col*32+(tid%WThreads)*WVec*4);
            #pragma unroll
            for (uint j=0;j<XVec;++j) xtile[j]=packed_float4(x[j]);
            #pragma unroll
            for (uint j=0;j<WVec;++j) ytile[j]=packed_float4(w[j]);
        } else for (uint item=tid;item<(Rows+N)*8;item+=Threads) {
            const uint i=item/8,v=(item%8)*4;
            const uint k=base+v;
            float4 values=0;
            if (i<Rows) {
                if (mr+i<p.rows && k<p.in_width)
                    values=float4(*reinterpret_cast<device const packed_float4*>(input+(mr+i)*p.in_width+k));
                for (uint j=0;j<4;++j) left[i*32+v+j]=Scalar(values[j]);
            } else {
                const uint o=i-Rows;
                if (nr+o<p.out_width && k<p.in_width)
                    values=weight4<Format>(weights+p.weight_offset+(nr+o)*p.weight_stride,k,lane);
                for (uint j=0;j<4;++j) right[o*32+v+j]=Scalar(values[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k=0;k<32;k+=8) {
            Fragment a0,a1;
            simdgroup_load(a0,left+r*32+k,32);
            simdgroup_load(a1,left+(r+8)*32+k,32);
            for (uint col=0;col<4;++col) {
                Fragment b;
                simdgroup_load(b,right+(c+col*8)*32+k,32,ulong2(0),true);
                simdgroup_multiply_accumulate(accum[col],a0,b,accum[col]);
                simdgroup_multiply_accumulate(accum[col+4],a1,b,accum[col+4]);
            }
        }
        if constexpr (!WideQ8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if constexpr (WideQ8) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=0;i<8;++i)
        simdgroup_store(accum[i],scratch+(r+i/4*8)*N+c+(i%4)*8,N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint item=tid;item<Rows*N;item+=Threads) {
        const uint row=mr+item/N,col=nr+item%N;
        if (row<p.rows && col<p.out_width) y[output_index(p,row,col)]=epilogue(scratch[item],bias,residual,p,row,col);
    }
}
#define ENC_TILE(NAME,F,R,N,H) \
kernel void NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]],device const float* residual [[buffer(3)]], \
    device float* y [[buffer(4)]],constant Dispatch& p [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tile[(R+N)*32]; \
    encoder_tile<F,R,N,H>(x,w,bias,residual,y,p,group,tid,sg,lane,tile); \
}
#define ENC_FORMAT(NAME,F) \
    ENC_TILE(encoder32_##NAME,F,32,64,false) \
    ENC_TILE(encoder64_##NAME,F,64,64,false)

ENC_FORMAT(f32,0)
ENC_FORMAT(f16,1)
ENC_FORMAT(q4_0,2)
ENC_FORMAT(q8_0,8)
ENC_FORMAT(q3_k,11)
ENC_FORMAT(q4_k,12)
#ifdef MIXED_K
ENC_FORMAT(q5_k,13)
ENC_FORMAT(q6_k,14)
#endif
ENC_TILE(decode_down64_q8_0,8,64,32,false)

template<uint Format,uint Rows>
inline void gate_tile(device const float* input,device const uchar* wg,device const uchar* wu,
    device const float* gb,device const float* ub,device float* product,constant Dispatch& p,
    uint2 group,uint tid,uint sg,uint lane,threadgroup float* scratch) {
    constexpr uint TileN=32,Threads=Rows*4;
    auto left=scratch;
    auto gate=scratch+Rows*32;
    auto up=gate+TileN*32;
    const uint mr=group.y*Rows,nr=group.x*TileN,r=(sg>>1)*16,c=(sg&1)*16;
    simdgroup_float8x8 g[4],u[4];
    for (uint j=0;j<4;++j) {
        g[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        u[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    for (uint base=0;base<p.in_width;base+=32) {
        for (uint item=tid;item<Rows*8;item+=Threads) {
            const uint row=item/8,v=(item%8)*4,k=base+v;
            float4 x=0;
            if (mr+row<p.rows && k<p.in_width)
                x=float4(*reinterpret_cast<device const packed_float4*>(input+(mr+row)*p.in_width+k));
            for (uint j=0;j<4;++j) left[row*32+v+j]=x[j];
        }
        for (uint item=tid;item<TileN*8;item+=Threads) {
            const uint col=item/8,v=(item%8)*4,k=base+v;
            float4 w0=0,w1=0;
            if (nr+col<p.out_width && k<p.in_width) {
                w0=weight4<Format>(wg+(nr+col)*p.weight_stride,k,lane);
                w1=weight4<Format>(wu+(nr+col)*p.weight_stride,k,lane);
            }
            for (uint j=0;j<4;++j) {
                gate[col*32+v+j]=w0[j];up[col*32+v+j]=w1[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k=0;k<32;k+=8) {
            simdgroup_float8x8 a0,a1,g0,g1,u0,u1;
            simdgroup_load(a0,left+r*32+k,32);
            simdgroup_load(a1,left+(r+8)*32+k,32);
            simdgroup_load(g0,gate+c*32+k,32,ulong2(0),true);
            simdgroup_load(g1,gate+(c+8)*32+k,32,ulong2(0),true);
            simdgroup_load(u0,up+c*32+k,32,ulong2(0),true);
            simdgroup_load(u1,up+(c+8)*32+k,32,ulong2(0),true);
            simdgroup_multiply_accumulate(g[0],a0,g0,g[0]);
            simdgroup_multiply_accumulate(g[1],a0,g1,g[1]);
            simdgroup_multiply_accumulate(g[2],a1,g0,g[2]);
            simdgroup_multiply_accumulate(g[3],a1,g1,g[3]);
            simdgroup_multiply_accumulate(u[0],a0,u0,u[0]);
            simdgroup_multiply_accumulate(u[1],a0,u1,u[1]);
            simdgroup_multiply_accumulate(u[2],a1,u0,u[2]);
            simdgroup_multiply_accumulate(u[3],a1,u1,u[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    gate=scratch;
    up=scratch+Rows*TileN;
    for (uint i=0;i<4;++i) {
        const uint at=(r+i/2*8)*TileN+c+(i%2)*8;
        simdgroup_store(g[i],gate+at,32);
        simdgroup_store(u[i],up+at,32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<Rows*TileN;i+=Threads) {
        const uint row=mr+i/32,col=nr+i%32;
        if (row<p.rows && col<p.out_width)
            product[row*p.out_width+col]=silu(gate[i]+((p.flags&1) ? gb[col] : 0))*(up[i]+((p.flags&2) ? ub[col] : 0));
    }
}
#define GATE_TILE(NAME,F,R) \
kernel void encoder_gate##R##_##NAME(device const float* x [[buffer(0)]],device const uchar* wg [[buffer(1)]], \
    device const uchar* wu [[buffer(2)]],device const float* gb [[buffer(3)]], \
    device const float* ub [[buffer(4)]],device float* product [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[(R+64)*32]; \
    gate_tile<F,R>(x,wg,wu,gb,ub,product,p,group,tid,sg,lane,scratch); \
}
GATE_TILE(f32,0,32)
GATE_TILE(f32,0,64)
GATE_TILE(f16,1,32)
GATE_TILE(f16,1,64)
GATE_TILE(q4_0,2,32)
GATE_TILE(q4_0,2,64)
GATE_TILE(q8_0,8,32)
GATE_TILE(q8_0,8,64)
GATE_TILE(q4_k,12,32)
#ifdef MIXED_K
GATE_TILE(q5_k,13,32)
GATE_TILE(q6_k,14,32)
#endif
GATE_TILE(q4_k,12,64)
#ifdef MIXED_K
GATE_TILE(q5_k,13,64)
GATE_TILE(q6_k,14,64)
#endif
GATE_TILE(q3_k,11,32)
GATE_TILE(q3_k,11,64)
