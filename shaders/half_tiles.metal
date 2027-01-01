#include "decode_linear.metal"

// Four K fragments, each with a contiguous 8x8 layout for conflict-free loads.
constant uint kHalfStride=40;
inline uint fragment_index(uint row,uint k,uint rows) {
    return (k/8*(rows/8)+row/8)*64;
}

// Four lanes share one 32-value quant group. Q4_K caches all eight scale/min
// pairs across the four lanes for the lifetime of a 256-value superblock.
inline float4 q4k_factors(device const uchar* row,uint lane) {
    const uint g=lane&3;
    const ushort leader=ushort(lane&~3u);
    float d=0,dmin=0;
    if (g==0) {
        device const half* factors=reinterpret_cast<device const half*>(row);
        d=float(factors[0]);dmin=float(factors[1]);
    }
    d=simd_shuffle(d,leader);dmin=simd_shuffle(dmin,leader);
    const auto s=row+4;
    const uint low=s[g],mid=s[g+4],high=s[g+8];
    return {d*float(low&63),dmin*float(mid&63),
            d*float((high&15)|((low>>6)<<4)),dmin*float((high>>4)|((mid>>6)<<4))};
}

template<uint Format>
inline half4 half_weight4(device const uchar* row,uint k,uint j,uint lane,float4 factors) {
    if constexpr (Format>=13) return half4(weight4<Format>(row,k+j,lane));
    if (Format==0) return half4(float4(*reinterpret_cast<device const packed_float4*>(row+4*(k+j))));
    if (Format==1) return half4(*reinterpret_cast<device const packed_half4*>(row+2*(k+j)));
    if (Format==8 || Format==2) {
        row+=(k>>5)*(Format==8 ? 34 : 18);
        if (Format==8) return half4(factors.x*float4(*reinterpret_cast<device const packed_char4*>(row+2+j)));
        const uchar4 packed=*reinterpret_cast<device const packed_uchar4*>(row+2+(j&15));
        return half4(factors.x*(float4((packed>>((j>>4)*4))&uchar4(15))-8.0f));
    }
    if (Format==11) return half4(q3k_values4(row+(k>>8)*110,(k&255)+j,factors.x));
    const uint g=(k>>5)&7;
    const ushort from=ushort((lane&~3u)+(g&3));
    const float d=simd_shuffle(g<4 ? factors.x : factors.z,from);
    const float minimum=simd_shuffle(g<4 ? factors.y : factors.w,from);
    const auto q=row+(k>>8)*144+16+32*(g>>1)+j;
    const uchar4 packed=*reinterpret_cast<device const packed_uchar4*>(q);
    return half4(d*float4((packed>>((g&1)*4))&uchar4(15))-minimum);
}

template<uint Format>
inline float4 half_tile_factors(device const uchar* row,uint k,uint lane,float4 cached) {
    if (Format==12) return (k&255)==0 ? q4k_factors(row+(k>>8)*144,lane) : cached;
    if (Format==11) {
        float d=0;
        if ((lane&1)==0) d=q3k_scale(row+(k>>8)*110,((k&255)>>4)+((lane>>1)&1));
        return float4(simd_shuffle(d,ushort(lane&~1u)),0,0,0);
    }
    if (Format==8 || Format==2) {
        float d=0;
        if ((lane&3)==0)
            d=float(*reinterpret_cast<device const half*>(row+(k>>5)*(Format==8 ? 34 : 18)));
        return float4(simd_shuffle(d,ushort(lane&~3u)),0,0,0);
    }
    return 0;
}

template<uint Format,uint Cols,uint Threads>
inline void stage_half_weights(device const uchar* weights,threadgroup half* tile,
    constant Dispatch& p,uint col0,uint k,uint tid,uint lane,
    thread float4 (&cached)[(Cols*4+Threads-1)/Threads]) {
    constexpr uint Iterations=(Cols*4+Threads-1)/Threads;
    for (uint i=0;i<Iterations;++i) {
        const uint work=tid+i*Threads,c=work/4,j=(work&3)*8;
        if (c>=Cols) break;
        half4 a=0,b=0;
        if (col0+c<p.out_width) {
            auto row=weights+uint64_t(col0+c)*p.weight_stride+p.weight_offset;
            cached[i]=half_tile_factors<Format>(row,k,lane,cached[i]);
            a=half_weight4<Format>(row,k,j,lane,cached[i]);
            b=half_weight4<Format>(row,k,j+4,lane,cached[i]);
        }
        auto dst=tile+fragment_index(c,j,Cols)+(c&7);
        #pragma unroll
        for (uint z=0;z<4;++z) {
            dst[z*8]=a[z];
            dst[(z+4)*8]=b[z];
        }
    }
}

template<uint Rows,uint Threads,typename Input>
inline void stage_half_input(device const Input* x,threadgroup half* tile,
                            constant Dispatch& p,uint first,uint k,uint tid) {
    for (uint work=tid;work<Rows*4;work+=Threads) {
        const uint row=work/4,j=(work&3)*8;
        half4 a=0,b=0;
        if (first+row<p.rows) {
            auto v=x+uint64_t(first+row)*p.in_width+k+j;
            a=half4(*reinterpret_cast<device const vec<Input,4>*>(v));
            b=half4(*reinterpret_cast<device const vec<Input,4>*>(v+4));
        }
        auto dst=tile+fragment_index(row,j,Rows)+(row&7)*8;
        *reinterpret_cast<threadgroup half4*>(dst)=a;
        *reinterpret_cast<threadgroup half4*>(dst+4)=b;
    }
}

template<uint Format>
inline void load_half16(device const uchar* row,uint k,uint first,thread half4 (&values)[4]) {
    if constexpr (Format>=13) {
        for (uint i=0;i<4;++i) values[i]=half4(weight4<Format>(row,k+first+4*i,0));
    } else if constexpr (Format==0 || Format==1) {
        #pragma unroll
        for (uint i=0;i<4;++i) {
            if constexpr (Format==0) values[i]=half4(*reinterpret_cast<device const packed_float4*>(row+4*(k+first+4*i)));
            else values[i]=half4(*reinterpret_cast<device const packed_half4*>(row+2*(k+first+4*i)));
        }
    } else if constexpr (Format==8 || Format==2) {
        auto block=row+(k>>5)*(Format==8 ? 34 : 18);
        const float d=float(*reinterpret_cast<device const half*>(block));
        #pragma unroll
        for (uint i=0;i<4;++i) {
            if constexpr (Format==8)
                values[i]=half4(d*float4(*reinterpret_cast<device const packed_char4*>(block+2+first+4*i)));
            else {
                const auto q=uchar4(*reinterpret_cast<device const packed_uchar4*>(block+2+4*i));
                values[i]=half4(d*(float4((q>>(first/4))&uchar4(15))-8.0f));
            }
        }
    } else if constexpr (Format==11) {
        auto block=row+(k>>8)*110;
        const uint j=(k&255)+first;
        const float d=q3k_scale(block,j>>4);
        #pragma unroll
        for (uint i=0;i<4;++i) values[i]=half4(q3k_values4(block,j+i*4,d));
    } else {
        auto block=row+(k>>8)*144;
        const uint g=(k>>5)&7;
        auto s=block+4;
        const uint sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        const uint mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        auto factors=reinterpret_cast<device const half*>(block);
        const float d=float(factors[0])*float(sc), minimum=float(factors[1])*float(mn);
        auto codes=block+16+32*(g>>1)+first;
        #pragma unroll
        for (uint i=0;i<4;++i) {
            const auto q=uchar4(*reinterpret_cast<device const packed_uchar4*>(codes+4*i));
            values[i]=half4(d*float4((q>>((g&1)*4))&uchar4(15))-minimum);
        }
    }
}
template<uint Cols>
inline void stage_half16(threadgroup half* tile,uint c,uint j,thread const half4 (&values)[4]) {
    #pragma unroll
    for (uint i=0;i<16;++i)
        tile[fragment_index(c,j+i,Cols)+(i&7)*8+(c&7)]=values[i/4][i%4];
}

template<uint Format,uint Rows,typename Input,bool Scaled,bool RegisterTile=false,bool Head=false>
inline void half_matrix(device const Input* x,device const uchar* w,device const float* bias,
    device const float* residual,device float* y,device const float* scales,constant Dispatch& p,
    uint2 group,uint tid,uint sg,uint lane,threadgroup float* scratch) {
    constexpr uint Cols=64, Threads=Rows==16 ? 64 : 128;
    auto left=reinterpret_cast<threadgroup half*>(scratch);
    auto right=left+Rows*kHalfStride;
    const uint first=group.y*Rows,col0=group.x*Cols,r=(sg>>1)*16,c=(sg&1)*32;
    simdgroup_float8x8 acc[8];
    for (uint i=0;i<8;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    float4 cached[(Cols*4+Threads-1)/Threads]={};
    constexpr uint WeightLanes=Cols*2/Threads;
    device const uchar* weight_rows[WeightLanes];
    device const Input* input_row=nullptr;
    if constexpr (RegisterTile) {
        for (uint i=0;i<WeightLanes;++i)
            weight_rows[i]=w+uint64_t(min(col0+(tid+i*Threads)/2,p.out_width-1))*p.weight_stride+p.weight_offset;
        input_row=x+uint64_t(min(first+tid/4,p.rows-1))*p.in_width+(tid&3)*8;
    }
    for (uint base=0;base<p.in_width;base+=32) {
        if constexpr (RegisterTile) {
            // Fetch both operands while the preceding tile is still in use.
            const auto inputs=reinterpret_cast<device const vec<Input,4>*>(input_row+base);
            const auto lo=half4(inputs[0]),hi=half4(inputs[1]);
            half4 values[WeightLanes][4];
            #pragma unroll
            for (uint i=0;i<WeightLanes;++i) load_half16<Format>(weight_rows[i],base,(tid&1)*16,values[i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i=0;i<WeightLanes;++i) stage_half16<Cols>(right,(tid+i*Threads)/2,(tid&1)*16,values[i]);
            const uint row=tid/4,j=(tid&3)*8;
            auto dst=reinterpret_cast<threadgroup half4*>(left+fragment_index(row,j,Rows)+(row&7)*8);
            dst[0]=lo;dst[1]=hi;
        } else {
            stage_half_input<Rows,Threads>(x,left,p,first,base,tid);
            stage_half_weights<Format,Cols,Threads>(w,right,p,col0,base,tid,lane,cached);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            simdgroup_half8x8 a0,a1;
            simdgroup_load(a0,left+fragment_index(r,k,Rows),8);
            simdgroup_load(a1,left+fragment_index(r+8,k,Rows),8);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                simdgroup_half8x8 b;
                simdgroup_load(b,right+fragment_index(c+j*8,k,Cols),8);
                simdgroup_multiply_accumulate(acc[j],a0,b,acc[j]);
                simdgroup_multiply_accumulate(acc[j+4],a1,b,acc[j+4]);
            }
        }
        if constexpr (!RegisterTile) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Plain projections can store directly. Scaled down and residual/bias
    // epilogues scatter through the same storage once input tiles retire.
    if constexpr (Head) {
        if constexpr (RegisterTile) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=0;i<8;++i) simdgroup_store(acc[i],scratch+(r+i/4*8)*Cols+c+i%4*8,Cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto partial=reinterpret_cast<device HeadItem*>(y);
        for (uint row=sg;row<Rows && first+row<p.rows;row+=Threads/32) {
            HeadItem best{-INFINITY,0xffffffffu,0};
            for (uint col=lane;col<Cols && col0+col<p.out_width;col+=32) {
                const float score=scratch[row*Cols+col];
                best=choose_head(best,{score,col0+col,uint(!isfinite(score))});
            }
            best=reduce_head(best);
            if (lane==0) partial[(first+row)*p.keys+group.x]=best;
        }
    } else if (!Scaled && p.flags==0 && p.output_freq==0 && first+Rows<=p.rows && col0+Cols<=p.out_width) {
        for (uint i=0;i<8;++i)
            simdgroup_store(acc[i],y+uint64_t(first+r+i/4*8)*p.out_width+col0+c+i%4*8,p.out_width);
    } else {
        if constexpr (RegisterTile) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=0;i<8;++i) simdgroup_store(acc[i],scratch+(r+i/4*8)*Cols+c+i%4*8,Cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint work=tid;work<Rows*Cols;work+=Threads) {
            const uint row=first+work/Cols,col=col0+work%Cols;
            if (row<p.rows && col<p.out_width)
                y[output_index(p,row,col)]=epilogue(scratch[work]*(Scaled?scales[row]:1.0f),bias,residual,p,row,col);
        }
    }
}

#define INLINE_HALF_IMPL(NAME,F,ROWS,INPUT,SCALED,REG) \
kernel void NAME(device const INPUT* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]],device const float* res [[buffer(3)]],device float* y [[buffer(4)]], \
    device const float* scales [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[ROWS*64> (ROWS+64)*20 ? ROWS*64 : (ROWS+64)*20]; \
    half_matrix<F,ROWS,INPUT,SCALED,REG>(x,w,bias,res,y,scales,p,group,tid,sg,lane,scratch); \
}
#define INLINE_HALF(NAME,F,ROWS,INPUT,SCALED) INLINE_HALF_IMPL(NAME,F,ROWS,INPUT,SCALED,false)

template<uint Format,uint Rows,bool TileMax=false,bool DecoderTile=false,typename Input=float>
inline void half_gate(device const Input* x,device const uchar* wg,device const uchar* wu,
    device const float* gb,device const float* ub,device float* product,device float* maxima,constant Dispatch& p,
    uint2 group,uint tid,uint sg,uint lane,threadgroup float* scratch) {
    constexpr uint Cols=32,Threads=Rows*4;
    auto left=reinterpret_cast<threadgroup half*>(scratch);
    auto gate=left+Rows*kHalfStride;
    auto up=gate+Cols*kHalfStride;
    const uint first=group.y*Rows,col0=group.x*Cols,r=(sg>>1)*16,c=(sg&1)*16;
    simdgroup_float8x8 g[4],u[4];
    for (uint i=0;i<4;++i) {
        g[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        u[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    float4 cached_g[1]={},cached_u[1]={};
    const uint col=(tid/2)%Cols;
    auto weight=(tid<Cols*2 ? wg : wu)+uint64_t(min(col0+col,p.out_width-1))*p.weight_stride;
    const uint row=tid/4,j=(tid&3)*8;
    // Packed activations have shape [K/32, rows, 32], so a SIMD group
    // reads eight adjacent rows with no per-column FP32 conversion.
    constexpr bool PackedInput=sizeof(Input)==sizeof(half);
    const auto input=x+uint64_t(min(first+row,p.rows-1))*(PackedInput?32:p.in_width)+j;
    for (uint base=0;base<p.in_width;base+=32) {
        if constexpr (TileMax || DecoderTile) {
            const auto values=reinterpret_cast<device const vec<Input,4>*>(input+base*(PackedInput?p.rows:1));
            const auto lo=half4(values[0]),hi=half4(values[1]);
            if constexpr (DecoderTile) {
                half4 gvalues[4],uvalues[4];
                const auto offset=uint64_t(min(col0+col,p.out_width-1))*p.weight_stride;
                load_half16<Format>(wg+offset,base,(tid&1)*16,gvalues);
                load_half16<Format>(wu+offset,base,(tid&1)*16,uvalues);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                stage_half16<Cols>(gate,col,(tid&1)*16,gvalues);
                stage_half16<Cols>(up,col,(tid&1)*16,uvalues);
            } else {
                half4 coefficients[4];
                if (tid<Cols*4) load_half16<Format>(weight,base,(tid&1)*16,coefficients);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid<Cols*4) stage_half16<Cols>(tid<Cols*2 ? gate : up,col,(tid&1)*16,coefficients);
            }
            auto dst=reinterpret_cast<threadgroup half4*>(left+fragment_index(row,j,Rows)+(row&7)*8);
            dst[0]=lo;dst[1]=hi;
        } else {
            stage_half_input<Rows,Threads>(x,left,p,first,base,tid);
            stage_half_weights<Format,Cols,Threads>(wg,gate,p,col0,base,tid,lane,cached_g);
            stage_half_weights<Format,Cols,Threads>(wu,up,p,col0,base,tid,lane,cached_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            simdgroup_half8x8 a0,a1;
            simdgroup_load(a0,left+fragment_index(r,k,Rows),8);
            simdgroup_load(a1,left+fragment_index(r+8,k,Rows),8);
            #pragma unroll
            for (uint j=0;j<2;++j) {
                simdgroup_half8x8 gw,uw;
                simdgroup_load(gw,gate+fragment_index(c+j*8,k,Cols),8);
                simdgroup_load(uw,up+fragment_index(c+j*8,k,Cols),8);
                simdgroup_multiply_accumulate(g[j],a0,gw,g[j]);
                simdgroup_multiply_accumulate(g[j+2],a1,gw,g[j+2]);
                simdgroup_multiply_accumulate(u[j],a0,uw,u[j]);
                simdgroup_multiply_accumulate(u[j+2],a1,uw,u[j+2]);
            }
        }
        if constexpr (!TileMax && !DecoderTile) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if constexpr (TileMax || DecoderTile) threadgroup_barrier(mem_flags::mem_threadgroup);
    auto out_up=scratch+Rows*Cols;
    for (uint i=0;i<4;++i) {
        const uint off=(r+i/2*8)*Cols+c+i%2*8;
        simdgroup_store(g[i],scratch+off,Cols);
        simdgroup_store(u[i],out_up+off,Cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint work=tid;work<Rows*Cols;work+=Threads) {
        const uint row=first+work/Cols,col=col0+work%Cols;
        float value=0;
        if (row<p.rows && col<p.out_width) {
            const float logits=scratch[work]+((p.flags&1)?gb[col]:0.0f);
            value=silu(logits)*(out_up[work]+((p.flags&2)?ub[col]:0.0f));
            product[uint64_t(row)*p.out_width+col]=value;
        }
        if constexpr (TileMax) {
            const float maximum=simd_max(abs(value));
            if (lane==0 && row<p.rows) maxima[uint64_t(row)*((p.out_width+31)/32)+group.x]=maximum;
        }
    }
}

template<uint Format,bool Head=false>
inline void small_mma8(device const float* x,device const uchar* w,device const float* bias,
    device const float* residual,device float* y,constant Dispatch& p,uint2 group,uint tid,uint sg,
    threadgroup float* scratch) {
    constexpr uint Rows=8,Cols=64;
    auto a=reinterpret_cast<threadgroup half*>(scratch);
    auto b=a+Rows*32;
    const uint row0=group.y*Rows,col0=group.x*Cols;
    const uint c=tid/2,j=(tid&1)*16;
    const auto weight=w+uint64_t(min(col0+c,p.out_width-1))*p.weight_stride;
    const uint row=(tid/4)&7,k0=(tid&3)*8;
    const auto input=x+uint64_t(min(row0+row,p.rows-1))*p.in_width+k0;
    auto lo=make_filled_simdgroup_matrix<float,8,8>(0);
    auto hi=make_filled_simdgroup_matrix<float,8,8>(0);
    for (uint base=0;base<p.in_width;base+=32) {
        half4 values[4];
        load_half16<Format>(weight,base,j,values);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_half16<Cols>(b,c,j,values);
        if (tid<32) {
            auto dst=a+fragment_index(row,k0,Rows)+row*8;
            *reinterpret_cast<threadgroup half4*>(dst)=half4(*reinterpret_cast<device const float4*>(input+base));
            *reinterpret_cast<threadgroup half4*>(dst+4)=half4(*reinterpret_cast<device const float4*>(input+base+4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            simdgroup_half8x8 lhs,r0,r1;
            simdgroup_load(lhs,a+fragment_index(0,k,Rows),8);
            simdgroup_load(r0,b+fragment_index(sg*16,k,Cols),8);
            simdgroup_load(r1,b+fragment_index(sg*16+8,k,Cols),8);
            simdgroup_multiply_accumulate(lo,lhs,r0,lo);
            simdgroup_multiply_accumulate(hi,lhs,r1,hi);
        }
    }
    if constexpr (Head) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(lo,scratch+sg*16,Cols);simdgroup_store(hi,scratch+sg*16+8,Cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto results=reinterpret_cast<device HeadItem*>(y);
        const uint lane=tid&31;
        for (uint row=sg;row<Rows && row0+row<p.rows;row+=4) {
            HeadItem best{-INFINITY,0xffffffffu,0};
            for (uint col=lane;col<Cols && col0+col<p.out_width;col+=32) {
                const float score=scratch[row*Cols+col];
                best=choose_head(best,{score,col0+col,uint(!isfinite(score))});
            }
            best=reduce_head(best);
            if (lane==0) results[(row0+row)*p.keys+group.x]=best;
        }
    } else if (row0+Rows<=p.rows && col0+Cols<=p.out_width && p.flags==0) {
        auto dst=y+uint64_t(row0)*p.out_width+col0+sg*16;
        simdgroup_store(lo,dst,p.out_width);simdgroup_store(hi,dst+8,p.out_width);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(lo,scratch+sg*16,Cols);simdgroup_store(hi,scratch+sg*16+8,Cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<Rows*Cols;i+=128) {
            const uint r=row0+i/Cols,col=col0+i%Cols;
            if (r<p.rows && col<p.out_width) y[output_index(p,r,col)]=epilogue(scratch[i],bias,residual,p,r,col);
        }
    }
}

#define HALF_FORMAT(NAME,F) \
INLINE_HALF(encoder_half_##NAME,F,32,float,false) \
INLINE_HALF(encoder_down_half_##NAME,F,32,half,true) \
INLINE_HALF(decode_small_half_##NAME,F,16,float,false) \
INLINE_HALF_IMPL(enc_mm_##NAME,F,32,float,false,true) \
INLINE_HALF_IMPL(enc_down_##NAME,F,32,half,true,true) \
INLINE_HALF_IMPL(dec_mma_##NAME,F,16,float,false,true) \
kernel void dec_mma8_##NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]],device const float* res [[buffer(3)]],device float* y [[buffer(4)]], \
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float scratch[1152]; \
    small_mma8<F>(x,w,bias,res,y,p,group,tid,sg,scratch); \
} \
kernel void dec_gate2_##NAME(device const float* x [[buffer(0)]],device const uchar* wg [[buffer(1)]], \
    device const uchar* wu [[buffer(2)]],device const float* gb [[buffer(3)]],device const float* ub [[buffer(4)]], \
    device float* output [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[1600]; \
    half_gate<F,16,false,true>(x,wg,wu,gb,ub,output,nullptr,p,group,tid,sg,lane,scratch); \
} \
kernel void head_tile_mma_##NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device float* partial [[buffer(2)]],constant Dispatch& p [[buffer(3)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[1600]; \
    half_matrix<F,16,float,false,(F==8 || F==2),true>(x,w,x,x,partial,x,p,group,tid,sg,lane,scratch); \
} \
kernel void head_tile_mma8_##NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device float* partial [[buffer(2)]],constant Dispatch& p [[buffer(3)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float scratch[1152]; \
    small_mma8<F,true>(x,w,x,x,partial,p,group,tid,sg,scratch); \
} \
kernel void encoder_gate_half_##NAME(device const float* x [[buffer(0)]],device const uchar* wg [[buffer(1)]], \
    device const uchar* wu [[buffer(2)]],device const float* gb [[buffer(3)]],device const float* ub [[buffer(4)]], \
    device float* output [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[4096]; \
    half_gate<F,64>(x,wg,wu,gb,ub,output,nullptr,p,group,tid,sg,lane,scratch); \
} \
kernel void enc_gate2_##NAME(device const float* x [[buffer(0)]],device const uchar* wg [[buffer(1)]], \
    device const uchar* wu [[buffer(2)]],device const float* gb [[buffer(3)]],device const float* ub [[buffer(4)]], \
    device float* output [[buffer(5)]],device float* tile_max [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[4096]; \
    half_gate<F,64,true>(x,wg,wu,gb,ub,output,tile_max,p,group,tid,sg,lane,scratch); \
}

HALF_FORMAT(f32,0)
HALF_FORMAT(f16,1)
HALF_FORMAT(q4_0,2)
HALF_FORMAT(q8_0,8)
HALF_FORMAT(q3_k,11)
HALF_FORMAT(q4_k,12)
#ifdef MIXED_K
HALF_FORMAT(q5_k,13)
HALF_FORMAT(q6_k,14)
#endif

kernel void enc_gate_packed_q8_0(device const half* x [[buffer(0)]],device const uchar* wg [[buffer(1)]],
    device const uchar* wu [[buffer(2)]],device const float* gb [[buffer(3)]],device const float* ub [[buffer(4)]],
    device float* output [[buffer(5)]],device float* tile_max [[buffer(6)]],constant Dispatch& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4096];
    half_gate<8,64,true>(x,wg,wu,gb,ub,output,tile_max,p,group,tid,sg,lane,scratch);
}

// Direct register-fed 8-row Q8_0/Q4_0 MMA kernel: each SIMD group owns disjoint
// output columns, so avoiding threadgroup weight staging removes all K-loop
// barriers and threadgroup SRAM usage across Apple Silicon generations.
template<uint F>
inline float direct_code(device const uchar* b,uint i) {
    if constexpr (F==8) return float(reinterpret_cast<device const char*>(b+2)[i]);
    return float(int((b[2+(i&15)]>>((i>>4)*4))&15)-8);
}
template<uint F>
inline void direct_mma8(device const float* x,device const uchar* w,device const float* bias,
    device const float* residual,device float* y,constant Dispatch& p,uint2 group,uint sg,uint lane) {
    constexpr uint Rows=8,Cols=64;
    const uint row0=group.y*Rows,col0=group.x*Cols;
    const uint lrow=(lane/4 & 4)+(lane/2 & 3),lcol=(lane/4 & 2)*2+(lane%2)*2;
    const uint c0=col0+sg*16+lcol,c1=c0+8;
    const auto w00=w+uint64_t(min(c0,p.out_width-1))*p.weight_stride;
    const auto w01=w+uint64_t(min(c0+1,p.out_width-1))*p.weight_stride;
    const auto w10=w+uint64_t(min(c1,p.out_width-1))*p.weight_stride;
    const auto w11=w+uint64_t(min(c1+1,p.out_width-1))*p.weight_stride;
    const auto xrow=x+uint64_t(min(row0+lrow,p.rows-1))*p.in_width+lcol;
    auto lo=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    auto hi=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint base=0;base<p.in_width;base+=32) {
        const uint off=(base>>5)*(F==8 ? 34 : 18);
        const auto b00=w00+off,b01=w01+off,b10=w10+off,b11=w11+off;
        const float s00=float(*reinterpret_cast<device const half*>(b00));
        const float s01=float(*reinterpret_cast<device const half*>(b01));
        const float s10=float(*reinterpret_cast<device const half*>(b10));
        const float s11=float(*reinterpret_cast<device const half*>(b11));
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            const auto xv=*reinterpret_cast<device const packed_float2*>(xrow+base+k);
            simdgroup_half8x8 lhs,r0,r1;
            lhs.thread_elements()[0]=half(xv[0]);
            lhs.thread_elements()[1]=half(xv[1]);
            const uint qi=k+lrow;
            r0.thread_elements()[0]=half(s00*direct_code<F>(b00,qi));
            r0.thread_elements()[1]=half(s01*direct_code<F>(b01,qi));
            r1.thread_elements()[0]=half(s10*direct_code<F>(b10,qi));
            r1.thread_elements()[1]=half(s11*direct_code<F>(b11,qi));
            simdgroup_multiply_accumulate(lo,lhs,r0,lo);
            simdgroup_multiply_accumulate(hi,lhs,r1,hi);
        }
    }
    if (row0+Rows<=p.rows && col0+Cols<=p.out_width && p.flags==0) {
        auto dst=y+uint64_t(row0)*p.out_width+col0+sg*16;
        simdgroup_store(lo,dst,p.out_width);simdgroup_store(hi,dst+8,p.out_width);
        return;
    }
    const uint r=row0+lrow;
    if (r<p.rows) {
        if (c0<p.out_width) y[output_index(p,r,c0)]=epilogue(lo.thread_elements()[0],bias,residual,p,r,c0);
        if (c0+1<p.out_width) y[output_index(p,r,c0+1)]=epilogue(lo.thread_elements()[1],bias,residual,p,r,c0+1);
        if (c1<p.out_width) y[output_index(p,r,c1)]=epilogue(hi.thread_elements()[0],bias,residual,p,r,c1);
        if (c1+1<p.out_width) y[output_index(p,r,c1+1)]=epilogue(hi.thread_elements()[1],bias,residual,p,r,c1+1);
    }
}
kernel void dec_mma8_direct_q8_0(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],device const float* residual [[buffer(3)]],device float* y [[buffer(4)]],
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    direct_mma8<8>(x,w,bias,residual,y,p,group,sg,lane);
}
kernel void dec_mma8_direct_q4_0(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],device const float* residual [[buffer(3)]],device float* y [[buffer(4)]],
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    direct_mma8<2>(x,w,bias,residual,y,p,group,sg,lane);
}

kernel void scale_swiglu_rows(device const float* x [[buffer(0)]],device half* y [[buffer(1)]],
    device float* scales [[buffer(2)]],constant Dispatch& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[4];
    const uint64_t base=uint64_t(row)*p.in_width;
    float max_abs=0;
    for (uint col=tid;col<p.in_width;col+=128) max_abs=max(max_abs,abs(x[base+col]));
    max_abs=simd_max(max_abs);
    if (lane==0) maxima[sg]=max_abs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale=max(1.0f,max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]))/16384.0f);
    if (tid==0) scales[row]=scale;
    for (uint col=tid;col<p.in_width;col+=128) y[base+col]=half(x[base+col]/scale);
}

kernel void enc_pack_down_input(device const float* x [[buffer(0)]],device const float* tile_max [[buffer(1)]],
    device half* packed [[buffer(2)]],device float* scales [[buffer(3)]],constant Dispatch& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[4];
    const uint tiles=(p.in_width+31)/32;
    float value=0;
    for (uint i=tid;i<tiles;i+=128) value=max(value,tile_max[uint64_t(row)*tiles+i]);
    value=simd_max(value);
    if (lane==0) maxima[sg]=value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale=max(1.0f,max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]))/16384.0f);
    if (tid==0) scales[row]=scale;
    const auto base=uint64_t(row)*p.in_width;
    for (uint i=tid;i<p.in_width;i+=128) packed[base+i]=half(x[base+i]/scale);
}

// Runtime topology probe verifying the exact simdgroup 8x8 element mapping
// assumed by direct register-fed MMA kernels before enabling them.
kernel void probe_simd_lane_map(device const float* f_in [[buffer(0)]],
    device const half* h_in [[buffer(1)]],
    device const half* a_in [[buffer(2)]],
    device const half* b_in [[buffer(3)]],
    device float2* f_map [[buffer(4)]],
    device float2* h_map [[buffer(5)]],
    device float* mma_out [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 fm;
    simdgroup_load(fm,f_in,8);
    f_map[lane]=float2(fm.thread_elements()[0],fm.thread_elements()[1]);
    simdgroup_half8x8 hm;
    simdgroup_load(hm,h_in,8);
    h_map[lane]=float2(float(hm.thread_elements()[0]),float(hm.thread_elements()[1]));
    const uint lrow=(lane/4 & 4)+(lane/2 & 3),lcol=(lane/4 & 2)*2+(lane%2)*2;
    simdgroup_half8x8 a,b;
    a.thread_elements()[0]=a_in[lrow*8+lcol];
    a.thread_elements()[1]=a_in[lrow*8+lcol+1];
    b.thread_elements()[0]=b_in[lrow*8+lcol];
    b.thread_elements()[1]=b_in[lrow*8+lcol+1];
    auto c=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_multiply_accumulate(c,a,b,c);
    simdgroup_store(c,mma_out,8);
}
