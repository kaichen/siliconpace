#include "quant.metal"

// Lanes own four adjacent coefficients. Eight lanes share one 32-coefficient
// group, so quant scales are decoded by one lane and broadcast to the others.
template<uint Format>
inline float4 weight4(device const uchar* row, uint k, uint lane) {
    if (Format==0) return float4(*reinterpret_cast<device const packed_float4*>(row+4*k));
    if (Format==1) return float4(*reinterpret_cast<device const packed_half4*>(row+2*k));
    if (Format==8 || Format==2) {
        row+=(k>>5)*(Format==8 ? 34 : 18);
        float scale=0;
        if ((lane&7)==0) scale=float(*reinterpret_cast<device const half*>(row));
        scale=simd_shuffle(scale,ushort(lane&~7u));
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

template<uint F>
inline void qkv_dots(device const float* input,device const uchar* wq,device const uchar* wk,
    device const uchar* wv,device float* q,device float* k,device float* v,constant Dispatch& p,
    uint2 group,uint simd,uint lane) {
    const uint col=group.x*4+simd;
    if (col>=p.out_width) return;
    const uint a=p.origin, g=p.extent;
    device const uchar* w=col<a ? wq : (col<a+g ? wk : wv);
    device float* out=col<a ? q : (col<a+g ? k : v);
    const uint c=col<a ? col : (col<a+g ? col-a : col-a-g);
    const uint width=col<a ? a : g;
    w+=c*p.weight_stride;
    const uint first=group.y*4;
    float sums[4]={};
    for (uint i=lane*4;i<p.in_width;i+=128) {
        const auto wt=weight4<F>(w,i,lane);
        for (uint j=0;j<4;++j) {
            const uint row=first+j;
            if (row<p.rows)
                sums[j]+=dot(wt,float4(*reinterpret_cast<device const packed_float4*>(input+row*p.in_width+i)));
        }
    }
    for (uint j=0;j<4;++j) {
        const float score=simd_sum(sums[j]);
        if (lane==0 && first+j<p.rows) out[(first+j)*width+c]=score;
    }
}

template<uint F>
inline void gate_dots(device const float* input,device const uchar* gate,device const uchar* up,
    device const float* gb,device const float* ub,device float* product,constant Dispatch& p,
    uint2 group,uint simd,uint lane) {
    const uint col=group.x*4+simd, first=group.y*4;
    if (col>=p.out_width) return;
    gate+=col*p.weight_stride;up+=col*p.weight_stride;
    float g[4]={},u[4]={};
    for (uint i=lane*4;i<p.in_width;i+=128) {
        const auto wg=weight4<F>(gate,i,lane),wu=weight4<F>(up,i,lane);
        for (uint j=0;j<4;++j) {
            const uint row=first+j;
            if (row>=p.rows) break;
            const auto x=float4(*reinterpret_cast<device const packed_float4*>(input+row*p.in_width+i));
            g[j]+=dot(wg,x);u[j]+=dot(wu,x);
        }
    }
    for (uint j=0;j<4;++j) {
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

template<uint Format>
inline void head_max_mv(device const float* input,device const uchar* weights,device HeadItem* partial,
    constant Dispatch& p,uint2 group,uint sg,uint lane,threadgroup HeadItem* scratch) {
    constexpr uint Tile=32,Rows=4,Groups=8;
    const uint row0=group.y*Rows,col0=group.x*Tile+sg;
    HeadItem best[Rows];
    for(uint r=0;r<Rows;++r) best[r]={-INFINITY,0xffffffffu,0};
    for (uint col=col0;col<min((group.x+1)*Tile,p.out_width);col+=Groups) {
        const auto w=weights+uint64_t(col)*p.weight_stride;
        float sum[Rows]={};
        for (uint k=lane*4;k<p.in_width;k+=128) {
            const auto wt=weight4<Format>(w,k,lane);
            for (uint i=0;i<Rows;++i) if (row0+i<p.rows)
                sum[i]+=dot(wt,float4(*reinterpret_cast<device const packed_float4*>(input+(row0+i)*p.in_width+k)));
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
