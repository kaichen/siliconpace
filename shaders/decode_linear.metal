#include "quant.metal"
#include "norm_rope.metal"

// Eight lanes share one 32-coefficient block. For low rows the coalesced
// scale load avoids a branch and a shuffle on every four coefficients.
template<uint Format,bool Direct=false>
inline float4 weight4(device const uchar* row, uint k, uint lane) {
    if constexpr (Format>=13)
        return float4(weight_at(row,k,Format),weight_at(row,k+1,Format),weight_at(row,k+2,Format),weight_at(row,k+3,Format));
    if (Format==0) return float4(*reinterpret_cast<device const packed_float4*>(row+4*k));
    if (Format==1) return float4(*reinterpret_cast<device const packed_half4*>(row+2*k));
    if (Format==8 || Format==2) {
        row+=(k>>5)*(Format==8 ? 34 : 18);
        float scale=0;
        if (Direct || (lane&7)==0) scale=float(*reinterpret_cast<device const half*>(row));
        if (!Direct) scale=simd_shuffle(scale,ushort(lane&~7u));
        const uint j=k&31;
        if (Format==8)
            return scale*float4(*reinterpret_cast<device const packed_char4*>(row+2+j));
        const auto bytes=uchar4(*reinterpret_cast<device const packed_uchar4*>(row+2+(j&15)));
        const auto nibble=(bytes>>((j>>4)*4))&uchar4(15);
        return scale*(float4(nibble)-8.0f);
    }
    if (Format==11) {
        row+=(k>>8)*110;
        const uint j=k&255;
        float scale=0;
        if ((lane&3)==0) scale=q3k_scale(row,j>>4);
        return q3k_values4(row,j,simd_shuffle(scale,ushort(lane&~3u)));
    }
    row+=(k>>8)*144;
    const uint j=k&255,g=j>>5;
    float scale=0, minimum=0;
    if ((lane&7)==0) {
        device const uchar* s=row+4;
        const uint sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        const uint mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        device const half* factors=reinterpret_cast<device const half*>(row);
        scale=float(factors[0])*float(sc);
        minimum=float(factors[1])*float(mn);
    }
    scale=simd_shuffle(scale,ushort(lane&~7u));
    minimum=simd_shuffle(minimum,ushort(lane&~7u));
    const auto bytes=uchar4(*reinterpret_cast<device const packed_uchar4*>(row+16+32*(g>>1)+(j&31)));
    return scale*float4((bytes>>((g&1)*4))&uchar4(15))-minimum;
}
template<uint F,uint Tile>
inline void decode_dots(device const float* x,device const uchar* w,device const float* b,
    device const float* residual,device float* y,constant Dispatch& p,uint2 group,uint simd,uint lane) {
    const uint column=group.x*4+simd, first=group.y*Tile;
    if (column>=p.out_width) return;
    w+=column*p.weight_stride;
    float sums[Tile]={};
    for (uint k=lane*4;k<p.in_width;k+=128) {
        const auto weights=weight4<F>(w,k,lane);
        for (uint j=0;j<Tile;++j) {
            const uint row=first+j;
            if (row<p.rows)
                sums[j]+=dot(weights,float4(*reinterpret_cast<device const packed_float4*>(x+row*p.in_width+k)));
        }
    }
    for (uint j=0;j<Tile;++j) {
        const auto acc=simd_sum(sums[j]);
        const uint row=first+j;
        if (lane==0 && row<p.rows) y[output_index(p,row,column)]=epilogue(acc,b,residual,p,row,column);
    }
}

#define DECODE_DENSE(NAME,FORMAT,TILE) \
kernel void NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device const float* b [[buffer(2)]],device const float* residual [[buffer(3)]], \
    device float* y [[buffer(4)]],constant Dispatch& p [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) {decode_dots<FORMAT,TILE>(x,w,b,residual,y,p,group,sg,lane);}

#define DECODE_FORMAT(NAME,FORMAT) \
    DECODE_DENSE(decode_gemv_##NAME,FORMAT,1) \
    DECODE_DENSE(decode_small_m_##NAME,FORMAT,4) \
    DECODE_DENSE(head_tile_##NAME,FORMAT,4)

DECODE_FORMAT(f32,0)
DECODE_FORMAT(f16,1)
DECODE_FORMAT(q4_0,2)
DECODE_FORMAT(q8_0,8)
DECODE_DENSE(decode_down8_q8_0,8,8)
DECODE_DENSE(decode_down2_q8_0,8,2)
DECODE_FORMAT(q3_k,11)
DECODE_FORMAT(q4_k,12)
#ifdef MIXED_K
DECODE_FORMAT(q5_k,13)
DECODE_FORMAT(q6_k,14)
#endif

inline float4 load_x(device const float* x) { return *reinterpret_cast<device const packed_float4*>(x); }
inline float4 load_x(threadgroup float* x) { return *reinterpret_cast<threadgroup float4*>(x); }

template<uint Rows,uint Width,typename Input>
inline void q4_pair(Input input,device const uchar* gate,device const uchar* up,constant Dispatch& p,
                    uint lane,thread float (&g)[Rows],thread float (&u)[Rows]) {
    // Each octet covers one block in both matrices. Each lane loads
    // four bytes once and accumulates both halves independently.
    const bool upper=lane&4;
    const auto w=upper ? up : gate;
    // Limit live weights for four rows and the runtime-width down projection.
    // Each accumulator still visits blocks in the original order.
    #pragma clang loop unroll_count(Width && Rows<4 ? 4 : 2)
    for (uint i=(lane&~4u)*4;i<(Width ? Width : p.in_width);i+=128) {
        const auto block=w+(i>>5)*18;
        const auto scale=float(*reinterpret_cast<device const half*>(block));
        const auto bytes=uchar4(*reinterpret_cast<device const packed_uchar4*>(block+2+(i&15)));
        const auto lo=scale*(float4(bytes&uchar4(15))-8.0f);
        const auto hi=scale*(float4(bytes>>4)-8.0f);
        for (uint j=0;j<Rows;++j) {
            const auto x=input+j*p.in_width+i;
            g[j]+=dot(lo,load_x(x));
            u[j]+=dot(hi,load_x(x+16));
        }
    }
    // Restore the original lane order before the two FP32 reductions.
    for (uint j=0;j<Rows;++j) {
        const float other=simd_shuffle_xor(upper ? g[j] : u[j],4);
        if (upper) g[j]=other;
        else u[j]=other;
    }
}

template<uint F,uint Rows=4,uint Width=0,typename Input>
inline void qkv_dots(Input input,device const uchar* wq,device const uchar* wk,
    device const uchar* wv,device float* q,device float* k,device float* v,constant Dispatch& p,
    uint2 group,uint simd,uint lane) {
    if constexpr (F==2 && Width) {
        const uint first=group.x*16+2*simd;
        if (first>=p.out_width) return;
        device const uchar* weights[2];
        device float* output[2];
        uint stride[2];
        for (uint n=0;n<2;++n) {
            const uint col=min(first+n,p.out_width-1),a=p.origin,b=a+p.extent;
            const uint c=col<a ? col : col<b ? col-a : col-b;
            weights[n]=(col<a ? wq : col<b ? wk : wv)+c*p.weight_stride;
            output[n]=(col<a ? q : col<b ? k : v)+c;
            stride[n]=col<a ? a : p.extent;
        }
        float sums[2][Rows]={};
        q4_pair<Rows,Width>(input,weights[0],weights[1],p,lane,sums[0],sums[1]);
        for (uint n=0;n<2 && first+n<p.out_width;++n) for (uint r=0;r<Rows;++r) {
            const float dot=simd_sum(sums[n][r]);
            if (!lane) output[n][r*stride[n]]=dot;
        }
        return;
    }
    const uint col=group.x*(Width ? 16 : 4)+simd;
    if (col>=p.out_width) return;
    const uint a=p.origin, g=p.extent;
    device const uchar* w=col<a ? wq : (col<a+g ? wk : wv);
    device float* out=col<a ? q : (col<a+g ? k : v);
    const uint c=col<a ? col : (col<a+g ? col-a : col-a-g);
    const uint width=col<a ? a : g;
    w+=c*p.weight_stride;
    const uint first=group.y*Rows;
    float sums[Rows]={};
    for (uint i=lane*4;i<(Width ? Width : p.in_width);i+=128) {
        const auto wt=weight4<F,(Width!=0)>(w,i,lane);
        for (uint j=0;j<Rows;++j) {
            const uint row=first+j;
            if (row<p.rows)
                sums[j]+=dot(wt,load_x(input+row*p.in_width+i));
        }
    }
    for (uint j=0;j<Rows;++j) {
        const float score=simd_sum(sums[j]);
        if (lane==0 && first+j<p.rows) out[(first+j)*width+c]=score;
    }
}

template<uint F,uint Rows=4,uint Width=0,typename Input>
inline void gate_dots(Input input,device const uchar* gate,device const uchar* up,
    device const float* gb,device const float* ub,device float* product,constant Dispatch& p,
    uint2 group,uint simd,uint lane) {
    const uint col=group.x*(Width ? 16 : 4)+simd, first=group.y*Rows;
    if (col>=p.out_width) return;
    gate+=col*p.weight_stride;up+=col*p.weight_stride;
    float g[Rows]={},u[Rows]={};
    if constexpr (F==2 && Width) {
        q4_pair<Rows,Width>(input,gate,up,p,lane,g,u);
    } else for (uint i=lane*4;i<(Width ? Width : p.in_width);i+=128) {
        const auto wg=weight4<F,(Width!=0)>(gate,i,lane),wu=weight4<F,(Width!=0)>(up,i,lane);
        for (uint j=0;j<Rows;++j) {
            const uint row=first+j;
            if (row>=p.rows) break;
            const auto x=load_x(input+row*p.in_width+i);
            g[j]+=dot(wg,x);u[j]+=dot(wu,x);
        }
    }
    for (uint j=0;j<Rows;++j) {
        const float gd=simd_sum(g[j]),ud=simd_sum(u[j]);
        if (lane==0 && first+j<p.rows)
            product[(first+j)*p.out_width+col]=silu(gd+((p.flags&1) ? gb[col] : 0))*(ud+((p.flags&2) ? ub[col] : 0));
    }
}
#define PAIRED(NAME,FORMAT) \
kernel void decode_qkv_##NAME(device const float* x [[buffer(0)]],device const uchar* wq [[buffer(1)]], \
    device const uchar* wk [[buffer(2)]],device const uchar* wv [[buffer(3)]],device float* q [[buffer(4)]], \
    device float* k [[buffer(5)]],device float* v [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) {qkv_dots<FORMAT>(x,wq,wk,wv,q,k,v,p,group,sg,lane);} \
kernel void decode_gate_up_##NAME(device const float* x [[buffer(0)]],device const uchar* g [[buffer(1)]], \
    device const uchar* u [[buffer(2)]],device const float* gb [[buffer(3)]],device const float* ub [[buffer(4)]], \
    device float* y [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) {gate_dots<FORMAT>(x,g,u,gb,ub,y,p,group,sg,lane);}

PAIRED(f32,0)
PAIRED(f16,1)
PAIRED(q4_0,2)
PAIRED(q8_0,8)
PAIRED(q3_k,11)
PAIRED(q4_k,12)
#ifdef MIXED_K
PAIRED(q5_k,13)
PAIRED(q6_k,14)
#endif

template<uint Format,uint Rows=4,uint Width=0,typename Input>
inline void head_max_mv(Input input,device const uchar* weights,device HeadItem* partial,
    constant Dispatch& p,uint2 group,uint sg,uint lane,threadgroup HeadItem* scratch) {
    constexpr uint Tile=32,Groups=8;
    const uint row0=group.y*Rows,col0=group.x*Tile+sg;
    HeadItem best[Rows];
    for(uint r=0;r<Rows;++r) best[r]={-INFINITY,0xffffffffu,0};
    if constexpr (Format==2 && Width) {
        const uint end=min((group.x+1)*Tile,p.out_width);
        for (uint col=col0;col<end;col+=2*Groups) {
            float a[Rows]={},b[Rows]={};
            q4_pair<Rows,Width>(input,weights+col*p.weight_stride,
                weights+min(col+Groups,end-1)*p.weight_stride,p,lane,a,b);
            for (uint r=0;r<Rows;++r) {
                const float u=simd_sum(a[r]),v=simd_sum(b[r]);
                best[r]=choose_head(best[r],{u,col,uint(!isfinite(u))});
                if (col+Groups<end) best[r]=choose_head(best[r],{v,col+Groups,uint(!isfinite(v))});
            }
        }
    } else for (uint col=col0;col<min((group.x+1)*Tile,p.out_width);col+=Groups) {
        const auto w=weights+uint64_t(col)*p.weight_stride;
        float sum[Rows]={};
        for (uint k=lane*4;k<(Width ? Width : p.in_width);k+=128) {
            const auto wt=weight4<Format,(Width!=0)>(w,k,lane);
            for (uint i=0;i<Rows;++i) if (row0+i<p.rows)
                sum[i]+=dot(wt,load_x(input+(row0+i)*p.in_width+k));
        }
        for (uint i=0;i<Rows;++i) {
            const float score=simd_sum(sum[i]);
            best[i]=choose_head(best[i],{score,col,uint(!isfinite(score))});
        }
    }
    if (lane==0) for (uint i=0;i<Rows;++i) scratch[i*Groups+sg]=best[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg!=0) return;
    for (uint i=0;i<Rows && row0+i<p.rows;++i) {
        const auto item=lane<Groups ? scratch[i*Groups+lane] : HeadItem{-INFINITY,0xffffffffu,0};
        const auto winner=reduce_head(item);
        if (lane==0) partial[(row0+i)*p.keys+group.x]=winner;
    }
}
#define HEAD_MV(NAME,F) \
kernel void head_tile_max_##NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device HeadItem* partial [[buffer(2)]],constant Dispatch& p [[buffer(3)]], \
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup HeadItem scratch[32]; \
    head_max_mv<F>(x,w,partial,p,group,sg,lane,scratch); \
}
HEAD_MV(f32,0)
HEAD_MV(f16,1)
HEAD_MV(q4_0,2)
HEAD_MV(q8_0,8)
HEAD_MV(q3_k,11)
HEAD_MV(q4_k,12)
#ifdef MIXED_K
HEAD_MV(q5_k,13)
HEAD_MV(q6_k,14)
#endif

kernel void dec_mv_q4_k(device const float* input [[buffer(0)]],device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],device const float* residual [[buffer(3)]],
    device float* output [[buffer(4)]],constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float x[4096],xsums[128];
    for (uint i=tid;i<p.in_width;i+=128) x[i]=input[group.y*p.in_width+i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=sg;i<p.in_width/32;i+=4) {
        const float s=simd_sum(x[i*32+lane]);
        if (lane==0) xsums[i]=s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col=group.x*4+sg;
    if (col>=p.out_width) return;
    auto w=weights+uint64_t(col)*p.weight_stride;
    float acc=0;
    for (uint k=lane*4;k<p.in_width;k+=128) {
        const uint j=k&255,g=j>>5;
        const auto block=w+(k>>8)*144;
        float scale=0,minimum=0;
        if ((lane&7)==0) {
            const auto s=block+4;
            const uint sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
            const uint mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
            const auto f=reinterpret_cast<device const half*>(block);
            scale=float(f[0])*float(sc);
            minimum=float(f[1])*float(mn);
            acc-=minimum*xsums[k/32];
        }
        scale=simd_shuffle(scale,ushort(lane&~7u));
        const auto q=uchar4(*reinterpret_cast<device const packed_uchar4*>(block+16+32*(g>>1)+(j&31)));
        const auto codes=float4((q>>((g&1)*4))&uchar4(15));
        acc+=scale*dot(codes,*reinterpret_cast<threadgroup float4*>(x+k));
    }
    const float sum=simd_sum(acc);
    if (lane==0) output[output_index(p,group.y,col)]=epilogue(sum,bias,residual,p,group.y,col);
}

// Selected slots stay fixed within a K-step wave. Only head_finish changes their
// stopped flags, between dispatches. The exit is uniform across the whole group.
inline bool wave_done(device const DecodeState* states,device const uint* selection,uint rows) {
    for (uint r=0;r<rows;++r) if (!states[selection[r]].stopped) return false;
    return true;
}

// One simdgroup per row preserves rms_rows' exact FP32 reduction order.
inline void cache_norm(device const float* x,device const float* gamma,threadgroup float* h,
                       constant Dispatch& p,uint sg,uint lane) {
    if (sg<p.rows) {
        x+=sg*p.in_width;
        h+=sg*p.in_width;
        float v[32],sum=0;
        #pragma unroll
        for (uint j=0;j<32;++j) {
            v[j]=x[lane+32*j];
            sum+=v[j]*v[j];
        }
        const float scale=rsqrt(simd_sum(sum)/1024.0f+p.epsilon);
        #pragma unroll
        for (uint j=0;j<32;++j) h[lane+32*j]=(v[j]*scale)*gamma[lane+32*j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<uint F,uint Rows,uint Width,typename Input>
inline void low_dense(Input x,device const uchar* w,device const float* b,device const float* residual,
                      device float* y,constant Dispatch& p,uint col,uint lane) {
    if constexpr (F==2) {
        col*=2;
        if (col>=p.out_width) return;
        float sums[2][Rows]={};
        q4_pair<Rows,Width>(x,w+col*p.weight_stride,w+min(col+1,p.out_width-1)*p.weight_stride,p,lane,sums[0],sums[1]);
        for (uint n=0;n<2 && col+n<p.out_width;++n) for (uint r=0;r<Rows;++r) {
            const float sum=simd_sum(sums[n][r]);
            if (!lane) y[r*p.out_width+col+n]=epilogue(sum,b,residual,p,r,col+n);
        }
        return;
    }
    if (col>=p.out_width) return;
    w+=col*p.weight_stride;
    float sums[Rows]={};
    for (uint i=lane*4;i<(Width ? Width : p.in_width);i+=128) {
        const auto wt=weight4<F,true>(w,i,lane);
        for (uint r=0;r<Rows;++r) sums[r]+=dot(wt,load_x(x+r*p.in_width+i));
    }
    for (uint r=0;r<Rows;++r) {
        const float sum=simd_sum(sums[r]);
        if (!lane) y[r*p.out_width+col]=epilogue(sum,b,residual,p,r,col);
    }
}

#define LOW_ARGS(I,J,K) device const DecodeState* states [[buffer(I)]],device const uint* selection [[buffer(J)]], \
    constant Dispatch& p [[buffer(K)]],uint2 group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]
#define LOW_NORM \
    if (wave_done(states,selection,p.rows)) return; \
    cache_norm(x,gamma,h,p,sg,lane);
#define LOW_ROWS(FN,F,X,W,...) \
    switch (p.rows) { \
    case 1: FN<F,1,W>(X,__VA_ARGS__); break; \
    case 2: FN<F,2,W>(X,__VA_ARGS__); break; \
    case 3: FN<F,3,W>(X,__VA_ARGS__); break; \
    case 4: FN<F,4,W>(X,__VA_ARGS__); break; \
    }
#define LOW_FORMAT(NAME,F) \
kernel void low_qkv_##NAME(device const float* x [[buffer(0)]],device const float* gamma [[buffer(1)]], \
    device const uchar* wq [[buffer(2)]],device const uchar* wk [[buffer(3)]],device const uchar* wv [[buffer(4)]], \
    device float* q [[buffer(5)]],device float* k [[buffer(6)]],device float* v [[buffer(7)]],LOW_ARGS(8,9,10),threadgroup float* h [[threadgroup(0)]]) { \
    LOW_NORM \
    LOW_ROWS(qkv_dots,F,h,1024,wq,wk,wv,q,k,v,p,group,sg,lane) \
} \
kernel void low_gate_##NAME(device const float* x [[buffer(0)]],device const float* gamma [[buffer(1)]], \
    device const uchar* g [[buffer(2)]],device const uchar* u [[buffer(3)]],device const float* gb [[buffer(4)]], \
    device const float* ub [[buffer(5)]],device float* y [[buffer(6)]],LOW_ARGS(7,8,9),threadgroup float* h [[threadgroup(0)]]) { \
    LOW_NORM \
    LOW_ROWS(gate_dots,F,h,1024,g,u,gb,ub,y,p,group,sg,lane) \
} \
kernel void low_cross_##NAME(device const float* x [[buffer(0)]],device const float* gamma [[buffer(1)]], \
    device const uchar* w [[buffer(2)]],device float* y [[buffer(3)]],LOW_ARGS(4,5,6),threadgroup float* h [[threadgroup(0)]]) { \
    LOW_NORM \
    LOW_ROWS(low_dense,F,h,1024,w,nullptr,nullptr,y,p,group.x*(F==2 ? 8 : 16)+sg,lane) \
} \
kernel void low_dense_##NAME(device const float* x [[buffer(0)]],device const uchar* w [[buffer(1)]], \
    device const float* b [[buffer(2)]],device const float* res [[buffer(3)]],device float* y [[buffer(4)]],LOW_ARGS(5,6,7)) { \
    if (wave_done(states,selection,p.rows)) return; \
    LOW_ROWS(low_dense,F,x,0,w,b,res,y,p,group.x*4+sg,lane) \
} \
kernel void low_head_##NAME(device const float* x [[buffer(0)]],device const float* gamma [[buffer(1)]], \
    device const uchar* w [[buffer(2)]],device HeadItem* partial [[buffer(3)]],LOW_ARGS(4,5,6),threadgroup float* h [[threadgroup(0)]]) { \
    if (wave_done(states,selection,p.rows)) return; \
    threadgroup HeadItem scratch[32]; \
    if constexpr (F==8) { \
        LOW_ROWS(head_max_mv,F,x,1024,w,partial,p,group,sg,lane,scratch) \
    } else { \
        cache_norm(x,gamma,h,p,sg,lane); \
        LOW_ROWS(head_max_mv,F,h,1024,w,partial,p,group,sg,lane,scratch) \
    } \
}
LOW_FORMAT(q8_0,8)
LOW_FORMAT(q4_0,2)
#ifdef LOW_Q3_K
LOW_FORMAT(q3_k,11)
#endif
#ifdef LOW_Q4_K
LOW_FORMAT(q4_k,12)
#endif
#undef LOW_FORMAT
#undef LOW_ARGS
#undef LOW_NORM
#undef LOW_ROWS
