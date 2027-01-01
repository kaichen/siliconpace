#include "half_tiles.metal"

struct ProjectionBlock {
    uint lo, hi, extra;
    float d, minimum;
};

inline uint projection_bytes(device const uchar* address) {
    return as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4*>(address)));
}
inline uint projection_byte(uint value,uint index) {return (value>>(8*index))&255;}

template<uint Format,uint Lanes,uint Count>
inline void projection_load(device const uchar* row,uint base,uint first,uint lane,
                            thread ProjectionBlock& cache,thread half4 (&values)[Count]) {
    if constexpr (Format>=13) {
        for (uint i=0;i<Count;++i) values[i]=half4(weight4<Format>(row,base+first+4*i,0));
    } else if constexpr (Format==8 || Format==2) {
        const auto block=row+(base/32)*(Format==8?34:18);
        const ushort leader=ushort(lane&~(Lanes-1));
        float d=lane==leader ? float(*reinterpret_cast<device const half*>(block)) : 0;
        d=simd_shuffle(d,leader);
        #pragma unroll
        for (uint i=0;i<Count;++i) {
            if constexpr (Format==8) {
                const auto codes=char4(*reinterpret_cast<device const packed_char4*>(block+2+first+4*i));
                values[i]=half4(d*float4(codes));
            } else {
                const ushort low_lane=ushort(lane&~(Lanes/2));
                uint codes=lane==low_lane ? projection_bytes(block+2+(first&15)+4*i) : 0;
                codes=simd_shuffle(codes,low_lane);
                const auto q=(as_type<uchar4>(codes)>>((first/16)*4))&uchar4(15);
                values[i]=half4(d*(float4(q)-8.0f));
            }
        }
    } else if constexpr (Format==11 || Format==12) {
        const auto block=row+(base/256)*(Format==11?110:144);
        if ((base&255)==0) {
            auto scales=block+(Format==11?96:4);
            cache.lo=projection_bytes(scales);
            cache.hi=projection_bytes(scales+4);
            cache.extra=projection_bytes(scales+8);
            auto factors=reinterpret_cast<device const half*>(block+(Format==11?108:0));
            cache.d=float(factors[0]);
            if constexpr (Format==12) cache.minimum=float(factors[1]);
        }
        if constexpr (Format==11) {
            const uint j=(base&255)+first,g=j/16;
            const uint low=projection_byte((g&4)?cache.hi:cache.lo,g&3)>>(4*(g/8));
            const uint high=projection_byte(cache.extra,g&3)>>(2*(g/4));
            const float d=cache.d*float(int((low&15)|((high&3)<<4))-32);
            #pragma unroll
            for (uint i=0;i<Count;++i) values[i]=half4(q3k_values4(block,j+4*i,d));
        } else {
            const uint g=(base/32)&7;
            const uint low=projection_byte(cache.lo,g&3),mid=projection_byte(cache.hi,g&3);
            const uint high=projection_byte(cache.extra,g&3);
            const float d=cache.d*float(g<4 ? low&63 : (high&15)|((low>>6)<<4));
            const float m=cache.minimum*float(g<4 ? mid&63 : (high>>4)|((mid>>6)<<4));
            const auto codes=block+16+32*(g/2)+first;
            #pragma unroll
            for (uint i=0;i<Count;++i) {
                const auto q=uchar4(*reinterpret_cast<device const packed_uchar4*>(codes+4*i));
                values[i]=half4(d*float4((q>>((g&1)*4))&uchar4(15))-m);
            }
        }
    } else {
        #pragma unroll
        for (uint i=0;i<Count;++i) {
            if constexpr (Format==0)
                values[i]=half4(*reinterpret_cast<device const packed_float4*>(row+4*(base+first+4*i)));
            else
                values[i]=half4(*reinterpret_cast<device const packed_half4*>(row+2*(base+first+4*i)));
        }
    }
}

template<uint Format,uint Rows,uint Stride,bool Double,typename Input,bool Scaled,bool Direct=false>
inline void projection_mma(device const Input* x,device const uchar* w,device const float* bias,
    device const float* residual,device float* y,device const float* scales,constant Dispatch& p,
    uint2 group,uint tid,uint simd,uint lane,threadgroup float* scratch) {
    constexpr uint Cols=64,Threads=Rows*4,Plane=(Rows+Cols)*Stride;
    const uint row0=group.y*Rows,col0=group.x*Cols,r=simd/2*16,c=simd%2*32;
    const auto xrow=x+uint64_t(min(row0+tid/4,p.rows-1))*p.in_width+(tid&3)*8;
    const auto wrow=w+uint64_t(min(col0+min(tid/2,Cols-1),p.out_width-1))*p.weight_stride+p.weight_offset;
    simdgroup_float8x8 accum[8];
    for (uint i=0;i<8;++i) accum[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    ProjectionBlock weight_cache{};
    auto planes=reinterpret_cast<threadgroup half*>(scratch);
    for (uint base=0;base<p.in_width;base+=32) {
        auto a=planes+(Double ? ((base/32)&1)*Plane : 0);
        auto b=a+Rows*Stride;
        half4 weights[4];
        if constexpr (!Direct) {
            if (tid<Cols*2) projection_load<Format,2>(wrow,base,(tid&1)*16,lane,weight_cache,weights);
        }
        const auto lhs=xrow+base;
        const auto a0=half4(*reinterpret_cast<device const vec<Input,4>*>(lhs));
        const auto a1=half4(*reinterpret_cast<device const vec<Input,4>*>(lhs+4));
        if constexpr (!Double) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!Direct && tid<Cols*2) {
            auto target=reinterpret_cast<threadgroup half4*>(b+(tid/2)*Stride+(tid&1)*16);
            #pragma unroll
            for (uint i=0;i<4;++i) target[i]=weights[i];
        }
        auto target=reinterpret_cast<threadgroup half4*>(a+(tid/4)*Stride+(tid&3)*8);
        target[0]=a0;target[1]=a1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            simdgroup_half8x8 x0,x1;
            simdgroup_load(x0,a+r*Stride+k,Stride);
            simdgroup_load(x1,a+(r+8)*Stride+k,Stride);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                simdgroup_half8x8 wc;
                if constexpr (Direct) {
                    const auto weights=reinterpret_cast<device const half*>(w+p.weight_offset);
                    simdgroup_load(wc,weights+uint64_t(col0+c+8*j)*p.in_width+base+k,p.in_width,ulong2(0),true);
                } else simdgroup_load(wc,b+(c+8*j)*Stride+k,Stride,ulong2(0),true);
                simdgroup_multiply_accumulate(accum[j],x0,wc,accum[j]);
                simdgroup_multiply_accumulate(accum[j+4],x1,wc,accum[j+4]);
            }
        }
    }
    if (!Scaled && p.flags==0 && p.output_freq==0 && row0+Rows<=p.rows && col0+Cols<=p.out_width) {
        for (uint i=0;i<8;++i)
            simdgroup_store(accum[i],y+uint64_t(row0+r+i/4*8)*p.out_width+col0+c+i%4*8,p.out_width);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=0;i<8;++i) simdgroup_store(accum[i],scratch+(r+i/4*8)*Cols+c+i%4*8,Cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0+Rows<=p.rows && col0+Cols<=p.out_width && p.output_freq==0) {
        for (uint i=tid;i<Rows*Cols;i+=Threads) {
            const uint row=row0+i/Cols,col=col0+i%Cols;
            y[uint64_t(row)*p.out_width+col]=epilogue(scratch[i]*(Scaled?scales[row]:1.0f),bias,residual,p,row,col);
        }
    } else {
        for (uint i=tid;i<Rows*Cols;i+=Threads) {
            const uint row=row0+i/Cols,col=col0+i%Cols;
            if (row<p.rows && col<p.out_width)
                y[output_index(p,row,col)]=epilogue(scratch[i]*(Scaled?scales[row]:1.0f),bias,residual,p,row,col);
        }
    }
}

template<uint Format,uint Rows,uint Stride>
inline void projection_gate(device const float* x,device const uchar* wg,device const uchar* wu,
    device const float* gb,device const float* ub,device float* product,device float* maxima,constant Dispatch& p,
    uint2 group,uint tid,uint simd,uint lane,threadgroup float* scratch) {
    constexpr uint Cols=32,Threads=Rows*4;
    const uint row0=group.y*Rows,col0=group.x*Cols,r=simd/2*16,c=simd%2*16;
    const auto xrow=x+uint64_t(min(row0+tid/4,p.rows-1))*p.in_width+(tid&3)*8;
    const auto wrow=(tid<Cols*4 ? wg : wu)+uint64_t(min(col0+(tid/4)%Cols,p.out_width-1))*p.weight_stride;
    const auto urow=wu+uint64_t(min(col0+tid/4,p.out_width-1))*p.weight_stride;
    ProjectionBlock cache{},up_cache{};
    auto a=reinterpret_cast<threadgroup half*>(scratch);
    auto g=a+Rows*Stride;
    auto u=g+Cols*Stride;
    simdgroup_float8x8 ga[4],ua[4];
    for (uint i=0;i<4;++i) {
        ga[i]=make_filled_simdgroup_matrix<float,8,8>(0);
        ua[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    }
    for (uint base=0;base<p.in_width;base+=32) {
        const uint j=(tid&3)*8;
        half4 weights[2],up_weights[2];
        projection_load<Format,4>(wrow,base,j,lane,cache,weights);
        if constexpr (Rows==32) projection_load<Format,4>(urow,base,j,lane,up_cache,up_weights);
        const auto lhs=xrow+base;
        const auto lhs0=half4(*reinterpret_cast<device const float4*>(lhs));
        const auto lhs1=half4(*reinterpret_cast<device const float4*>(lhs+4));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto dst=reinterpret_cast<threadgroup half4*>((tid<Cols*4?g:u)+((tid/4)%Cols)*Stride+j);
        dst[0]=weights[0];dst[1]=weights[1];
        if constexpr (Rows==32) {
            auto up_dst=reinterpret_cast<threadgroup half4*>(u+tid/4*Stride+j);
            up_dst[0]=up_weights[0];up_dst[1]=up_weights[1];
        }
        auto input=reinterpret_cast<threadgroup half4*>(a+tid/4*Stride+j);
        input[0]=lhs0;input[1]=lhs1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            simdgroup_half8x8 x0,x1;
            simdgroup_load(x0,a+r*Stride+k,Stride);
            simdgroup_load(x1,a+(r+8)*Stride+k,Stride);
            #pragma unroll
            for (uint j=0;j<2;++j) {
                simdgroup_half8x8 gw,uw;
                simdgroup_load(gw,g+(c+8*j)*Stride+k,Stride,ulong2(0),true);
                simdgroup_load(uw,u+(c+8*j)*Stride+k,Stride,ulong2(0),true);
                simdgroup_multiply_accumulate(ga[j],x0,gw,ga[j]);
                simdgroup_multiply_accumulate(ga[j+2],x1,gw,ga[j+2]);
                simdgroup_multiply_accumulate(ua[j],x0,uw,ua[j]);
                simdgroup_multiply_accumulate(ua[j+2],x1,uw,ua[j+2]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto up=scratch+Rows*Cols;
    for (uint i=0;i<4;++i) {
        const uint offset=(r+i/2*8)*Cols+c+i%2*8;
        simdgroup_store(ga[i],scratch+offset,Cols);
        simdgroup_store(ua[i],up+offset,Cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<Rows*Cols;i+=Threads) {
        const uint row=row0+i/Cols,col=col0+i%Cols;
        float value=0;
        if (row<p.rows && col<p.out_width) {
            value=silu(scratch[i]+((p.flags&1)?gb[col]:0.0f))*(up[i]+((p.flags&2)?ub[col]:0.0f));
            product[uint64_t(row)*p.out_width+col]=value;
        }
        const float maximum=simd_max(abs(value));
        if (lane==0 && row<p.rows) maxima[uint64_t(row)*((p.out_width+31)/32)+group.x]=maximum;
    }
}

#define PHASE5_PROJECTION(NAME,F,R,S,D,INPUT,SCALED) \
kernel void NAME(device const INPUT* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]],device const float* residual [[buffer(3)]], \
    device float* y [[buffer(4)]],device const float* scales [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    constexpr uint operands=(R+64)*S*(D?2:1)/2; \
    threadgroup float scratch[R*64>operands ? R*64 : operands]; \
    projection_mma<F,R,S,D,INPUT,SCALED>(x,w,bias,residual,y,scales,p,group,tid,simd,lane,scratch); \
}
#define PHASE5_GATE(NAME,F,R,S) \
kernel void NAME(device const float* x [[buffer(0)]],device const uchar* wg [[buffer(1)]], \
    device const uchar* wu [[buffer(2)]],device const float* gb [[buffer(3)]],device const float* ub [[buffer(4)]], \
    device float* y [[buffer(5)]],device float* maxima [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[R*64]; \
    projection_gate<F,R,S>(x,wg,wu,gb,ub,y,maxima,p,group,tid,simd,lane,scratch); \
}
#define PHASE5_FORMAT(NAME,F) \
PHASE5_PROJECTION(enc_m1_s32_##NAME,F,32,32,false,float,false) \
PHASE5_PROJECTION(enc_m1_s40_##NAME,F,32,40,false,float,false) \
PHASE5_PROJECTION(enc_m1_db_##NAME,F,32,32,true,float,false) \
PHASE5_PROJECTION(enc_m1_r64_##NAME,F,64,32,false,float,false) \
PHASE5_PROJECTION(enc_m1_down_##NAME,F,32,32,true,half,true) \
PHASE5_GATE(enc_m1_gate32_##NAME,F,32,32) \
PHASE5_GATE(enc_m1_gate64_##NAME,F,64,32)

PHASE5_FORMAT(f32,0)
PHASE5_FORMAT(f16,1)
PHASE5_FORMAT(q4_0,2)
PHASE5_FORMAT(q8_0,8)
PHASE5_FORMAT(q3_k,11)
PHASE5_FORMAT(q4_k,12)
#ifdef MIXED_K
PHASE5_FORMAT(q5_k,13)
PHASE5_FORMAT(q6_k,14)
#endif

kernel void enc_m1_direct_f16(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],device const float* residual [[buffer(3)]],device float* y [[buffer(4)]],
    device const float* scales [[buffer(5)]],constant Dispatch& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[2048];
    if ((group.x+1)*64<=p.out_width)
        projection_mma<1,32,32,false,float,false,true>(x,w,bias,residual,y,scales,p,group,tid,simd,lane,scratch);
    else
        projection_mma<1,32,32,false,float,false>(x,w,bias,residual,y,scales,p,group,tid,simd,lane,scratch);
}
