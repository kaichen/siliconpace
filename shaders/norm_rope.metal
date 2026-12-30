#include "common.metal"

inline float rms_scale(device const float* x, uint width, float eps, uint lane) {
    float s=0;
    for (uint i=lane;i<width;i+=32) s+=x[i]*x[i];
    return rsqrt(simd_sum(s)/float(width)+eps);
}
inline void rms_norm_head128(thread float (&q)[4], device const float* gamma, float eps, uint lane) {
    float s=0;
    #pragma unroll
    for (uint i=0;i<4;++i) s+=q[i]*q[i];
    const float scale=rsqrt(simd_sum(s)/128.0f+eps);
    #pragma unroll
    for (uint i=0;i<4;++i) q[i]=(q[i]*scale)*gamma[lane+32*i];
}
kernel void rms_rows(device const float* x [[buffer(0)]], device const float* gamma [[buffer(1)]],
    device float* y [[buffer(2)]], constant Dispatch& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    x+=row*p.in_width; y+=row*p.in_width;
    const float scale=rms_scale(x,p.in_width,p.epsilon,lane);
    for (uint i=lane;i<p.in_width;i+=32) y[i]=(x[i]*scale)*gamma[i];
}
// Convert once at the same FP32-to-FP16 boundary as the gate MMA.
kernel void enc_rms_packed(device const float* x [[buffer(0)]], device const float* gamma [[buffer(1)]],
    device half* y [[buffer(2)]], constant Dispatch& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    x+=row*p.in_width;
    const float scale=rms_scale(x,p.in_width,p.epsilon,lane);
    for (uint base=0;base<p.in_width;base+=32) {
        const uint i=base+lane;
        y[base*p.rows+row*32+lane]=half((x[i]*scale)*gamma[i]);
    }
}

kernel void qk_norm_rope(device float* input [[buffer(0)]], device const float* gamma [[buffer(1)]],
    device const DecodeState* state [[buffer(2)]], constant Dispatch& p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h=p.head_dim, row=group/p.heads;
    const uint position=p.flags==2 ? state[row].position : row+(p.flags ? state->position : 0);
    device float* x=input+group*h;
    const float scale=rms_scale(x,h,p.epsilon,lane);
    for (uint i=lane;i<h/2;i+=32) {
        const float left=(x[i]*scale)*gamma[i];
        const float right=(x[i+h/2]*scale)*gamma[i+h/2];
        const float angle=float(position)*pow(p.theta,-2.0f*float(i)/float(h));
        const float cs=cos(angle),sn=sin(angle);
        x[i]=left*cs-right*sn;
        x[i+h/2]=left*sn+right*cs;
    }
}

kernel void enc_qk_rms_rope(device float* q [[buffer(0)]],device float* k [[buffer(1)]],
    device const float* qnorm [[buffer(2)]],device const float* knorm [[buffer(3)]],
    device const float2* sincos_table [[buffer(4)]],device const Seq* seqs [[buffer(5)]],
    device const TileRef* rows [[buffer(6)]],constant Dispatch& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint index=group*4+sg,row=index/(2*p.heads),head=index%(2*p.heads),hd=p.head_dim;
    if (row>=p.rows) return;
    const TileRef tile=rows[row];
    const auto sequence=seqs[tile.sequence];
    const bool key=head>=p.heads;
    auto x=(key ? k : q)+((sequence.offset+tile.row)*p.heads+head%p.heads)*hd;
    auto gamma=key ? knorm : qnorm;
    const float scale=rms_scale(x,hd,p.epsilon,lane);
    for (uint i=lane;i<hd/2;i+=32) {
        const float left=(x[i]*scale)*gamma[i],right=(x[i+hd/2]*scale)*gamma[i+hd/2];
        const float2 trig=sincos_table[tile.row*(hd/2)+i];
        x[i]=left*trig.x-right*trig.y;
        x[i+hd/2]=left*trig.y+right*trig.x;
    }
}

kernel void enc_rope_panel(device float* raw [[buffer(0)]],device const float* gamma [[buffer(1)]],
    device const float2* table [[buffer(2)]],device half* packed [[buffer(3)]],
    device const uint* positions [[buffer(4)]],constant Dispatch& p [[buffer(5)]],uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint hd=p.head_dim,row=index/p.heads;
    raw+=index*hd;
    packed+=index*hd;
    const float scale=rms_scale(raw,hd,p.epsilon,lane);
    for (uint i=lane;i<hd/2;i+=32) {
        const float left=(raw[i]*scale)*gamma[i],right=(raw[i+hd/2]*scale)*gamma[i+hd/2];
        const uint position=p.flags ? positions[p.origin+row] : p.origin+row;
        const auto trig=table[position*(hd/2)+i];
        const float a=left*trig.x-right*trig.y,b=left*trig.y+right*trig.x;
        if (p.flags) {packed[i]=half(a);packed[i+hd/2]=half(b);}
        else {raw[i]=a;raw[i+hd/2]=b;}
    }
}

kernel void enc_store_half(device const float* x [[buffer(0)]],device half* output [[buffer(1)]],
    uint i [[thread_position_in_grid]]) { output[i]=half(x[i]); }

kernel void enc_copy_rows(device const float* x [[buffer(0)]],device float* output [[buffer(1)]],
    uint i [[thread_position_in_grid]]) { output[i]=x[i]; }

kernel void decode_qk_rope_append(device float* q [[buffer(0)]],device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],device const float* qnorm [[buffer(3)]],
    device const float* knorm [[buffer(4)]],device uchar* arena [[buffer(5)]],
    device const CacheSlot* slots [[buffer(6)]],device const DecodeState* state [[buffer(7)]],
    device const uint* selected [[buffer(8)]],constant Dispatch& p [[buffer(9)]],uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row=group.y, hd=p.head_dim;
    const uint slot=selected[row/p.origin];
    if (state[slot].stopped) return;
    const bool query=group.x<p.heads;
    const uint head=query ? group.x : group.x-p.heads;
    if (query) q+=(row*p.heads+head)*hd;
    else { k+=(row*p.kv_heads+head)*hd;v+=(row*p.kv_heads+head)*hd; }
    device const float* src=query ? q : k;
    device const float* norm=query ? qnorm : knorm;
    const float scale=rms_scale(src,hd,p.epsilon,lane);
    const uint pos=state[slot].position+row%p.origin;
    const uint kv_offset=(pos*p.kv_heads+head)*hd;
    device half* kc=reinterpret_cast<device half*>(arena+slots[slot].key)+kv_offset;
    device half* vc=reinterpret_cast<device half*>(arena+slots[slot].value)+kv_offset;
    for (uint i=lane;i<hd/2;i+=32) {
        const float left=(src[i]*scale)*norm[i],right=(src[i+hd/2]*scale)*norm[i+hd/2];
        const float angle=float(pos)*pow(p.theta,-2.0f*float(i)/float(hd));
        const float cs=cos(angle),sn=sin(angle);
        const float a=left*cs-right*sn,b=left*sn+right*cs;
        if (query) {q[i]=a;q[i+hd/2]=b;}
        else {kc[i]=half(a);kc[i+hd/2]=half(b);vc[i]=half(v[i]);vc[i+hd/2]=half(v[i+hd/2]);}
    }
}
