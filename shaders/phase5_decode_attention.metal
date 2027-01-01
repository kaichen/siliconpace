#include "attention.metal"

constant uint CrossPartial=FullCrossPartialFloats;

// Keep scores in fixed registers on full blocks. Only the final block needs
// key bounds checks. Both paths retain the same eight-key softmax update.
template<bool Full,typename T>
inline void full_cross_block(thread const float (&query)[4],device const T* key,device const T* value,
    uint stride,uint base,uint last,float dot_scale,uint lane,thread float& peak,thread float& mass,
    thread float (&moments)[4]) {
    const uint n=Full ? 8u : last-base;
    float scores[8], next=peak;
    #pragma unroll
    for (uint j=0;j<8;++j) if (j<n) {
        const auto k=key+uint64_t(base+j)*stride;
        float dot=0;
        #pragma unroll
        for (uint i=0;i<4;++i) dot+=query[i]*k[lane+32*i];
        scores[j]=simd_sum(dot)*dot_scale;
        next=max(next,scores[j]);
    }
    const float old=mass>0 ? exp(peak-next) : 0;
    mass*=old;
    for (uint i=0;i<4;++i) moments[i]*=old;
    #pragma unroll
    for (uint j=0;j<8;++j) if (j<n) {
        const auto v=value+uint64_t(base+j)*stride;
        const float f=exp(scores[j]-next);
        mass+=f;
        #pragma unroll
        for (uint i=0;i<4;++i) moments[i]+=f*v[lane+32*i];
    }
    peak=next;
}

template<typename T>
inline void full_cross_moments(device const float* q,device const T* key,device const T* value,
    device const float* q_gamma,uint flags,float eps,
    uint stride,uint first,uint last,float dot_scale,uint lane,thread float& peak,thread float& mass,
    thread float (&moments)[4]) {
    float query[4];
    #pragma unroll
    for (uint i=0;i<4;++i) query[i]=q[lane+32*i];
    if ((flags & 1) && first<last) rms_norm_head128(query,q_gamma,eps,lane);
    uint base=first;
    for (;base+8<=last;base+=8)
        full_cross_block<true>(query,key,value,stride,base,last,dot_scale,lane,peak,mass,moments);
    if (base<last)
        full_cross_block<false>(query,key,value,stride,base,last,dot_scale,lane,peak,mass,moments);
}

// Preserve the 2x2 partition boundaries and order of the split production reduction.
template<typename T>
inline void fused_cross(device const float* q,device const uchar* arena,device const CacheSlot* slots,
    device const DecodeState* state,device const uint* selected,device float* output,
    device const float* q_gamma,constant Dispatch& p,
    uint2 group,uint simd,uint lane,threadgroup float* split) {
    const uint row=group.y,head=group.x,slot=selected[row/p.origin],stripe=row*p.heads+head;
    const uint n=state[slot].stopped ? 0 : slots[slot].frames;
    const uint a=n*(simd/2)/2,b=n*(simd/2+1)/2;
    const uint first=a+(b-a)*(simd%2)/2,last=a+(b-a)*(simd%2+1)/2;
    const auto k=reinterpret_cast<device const T*>(arena+slots[slot].cross_key)+head*128;
    const auto v=reinterpret_cast<device const T*>(arena+slots[slot].cross_value)+head*128;
    float peak=-INFINITY,mass=0,weighted[4]={};
    full_cross_moments(q+stripe*128,k,v,q_gamma,p.flags,p.epsilon,p.heads*128,first,last,p.scale,lane,peak,mass,weighted);
    auto here=split+simd*CrossPartial;
    if (lane==0) {here[0]=peak;here[1]=mass;}
    for (uint i=0;i<4;++i) here[2+lane+i*32]=weighted[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd!=0) return;
    float weights[4],peaks[2],masses[2];
    for (uint j=0;j<2;++j) {
        auto pair=split+2*j*CrossPartial;
        peaks[j]=max(pair[0],pair[CrossPartial]);
        weights[2*j]=pair[1]>0 ? exp(pair[0]-peaks[j]) : 0;
        weights[2*j+1]=pair[CrossPartial+1]>0 ? exp(pair[CrossPartial]-peaks[j]) : 0;
        masses[j]=weights[2*j]*pair[1]+weights[2*j+1]*pair[CrossPartial+1];
    }
    const float maximum=max(peaks[0],peaks[1]);
    const float s0=masses[0]>0 ? exp(peaks[0]-maximum) : 0,s1=masses[1]>0 ? exp(peaks[1]-maximum) : 0;
    // The split merge accumulates partition 0 first. Fuse only the second
    // multiply into the add so rounding matches the two-dispatch path.
    const float total=fma(masses[1],s1,masses[0]*s0);
    for (uint i=0;i<4;++i) {
        const uint col=lane+i*32;
        auto v=split+2+col;
        const float m0=weights[0]*v[0]+weights[1]*v[CrossPartial];
        const float m1=weights[2]*v[2*CrossPartial]+weights[3]*v[3*CrossPartial];
        output[stripe*128+col]=total>0 ? fma(s1,m1,s0*m0)/total : 0;
    }
}

#define FUSED_CROSS(NAME,T) \
kernel void NAME(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]], \
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]], \
    device const uint* selected [[buffer(4)]],device float* output [[buffer(5)]], \
    device const float* q_gamma [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float split[4*CrossPartial]; \
    fused_cross<T>(q,arena,slots,state,selected,output,q_gamma,p,group,simd,lane,split); \
}
FUSED_CROSS(decode_cross_fused,float)
// Each lane owns (lane, lane+32, lane+64, lane+96) in one half4.
// This keeps the RMS reduction order while streaming contiguous head frames.
inline void cross_half(device const float* q,device const uchar* arena,device const CacheSlot* slots,
    device const DecodeState* state,device const uint* selected,device float* output,
    device const float* gamma,constant Dispatch& p,uint3 group,uint sg,uint lane,uint groups,uint splits,
    threadgroup float* parts) {
    const uint slot=selected[group.y/p.origin],stripe=group.y*p.heads+group.x;
    const uint count=state[slot].stopped ? 0 : slots[slot].frames;
    const uint part=group.z*groups+sg;
    const uint first=count*part/(groups*splits),last=count*(part+1)/(groups*splits);
    const uint off=group.x*count*32+lane;
    auto keys=reinterpret_cast<device const half4*>(arena+slots[slot].cross_key)+off;
    auto values=reinterpret_cast<device const half4*>(arena+slots[slot].cross_value)+off;
    float query[4];
    for (uint i=0;i<4;++i) query[i]=q[stripe*128+lane+i*32];
    if (p.flags&1) rms_norm_head128(query,gamma,p.epsilon,lane);
    const float4 x(query[0],query[1],query[2],query[3]);
    float peak=-INFINITY,mass=0;
    float4 moment=0;
    for (uint start=first;start<last;start+=8) {
        float scores[8],next=peak;
        #pragma unroll
        for (uint j=0;j<8;++j) if (start+j<last) {
            scores[j]=simd_sum(dot(x,float4(keys[(start+j)*32])))*p.scale;
            next=max(next,scores[j]);
        }
        const float old=mass>0 ? exp(peak-next) : 0;
        mass*=old;moment*=old;
        #pragma unroll
        for (uint j=0;j<8;++j) if (start+j<last) {
            const float f=exp(scores[j]-next);
            mass+=f;moment+=f*float4(values[(start+j)*32]);
        }
        peak=next;
    }
    auto here=parts+sg*CrossPartial;
    if (!lane) {here[0]=peak;here[1]=mass;}
    for (uint i=0;i<4;++i) here[2+lane+i*32]=moment[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    peak=simd_max(lane<groups ? parts[lane*CrossPartial] : -INFINITY);
    mass=0;moment=0;
    for (uint j=0;j<groups;++j) {
        auto part=parts+j*CrossPartial;
        const float f=part[1]>0 ? exp(part[0]-peak) : 0;
        mass+=f*part[1];
        for (uint i=0;i<4;++i) moment[i]+=f*part[2+lane+i*32];
    }
    if (splits>1) {
        auto dst=output+(stripe*splits+group.z)*CrossPartial;
        if (!lane) {dst[0]=peak;dst[1]=mass;}
        for (uint i=0;i<4;++i) dst[2+lane+i*32]=moment[i];
    } else for (uint i=0;i<4;++i) output[stripe*128+lane+i*32]=mass>0 ? moment[i]/mass : 0;
}

#define HALF_CROSS(NAME,S,O) \
kernel void NAME(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]], \
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]], \
    device const uint* selected [[buffer(S)]],device float* output [[buffer(O)]], \
    device const float* gamma [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint3 group [[threadgroup_position_in_grid]],uint3 grid [[threadgroups_per_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]],uint groups [[simdgroups_per_threadgroup]]) { \
    threadgroup float parts[16*CrossPartial]; \
    cross_half(q,arena,slots,state,selected,output,gamma,p,group,sg,lane,groups,grid.z,parts); \
}
HALF_CROSS(decode_cross_fused_f16,4,5)
HALF_CROSS(decode_cross_f16,5,4)

kernel void decode_cross_partial(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]],
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]],
    device const uint* selected [[buffer(4)]],device float* partials [[buffer(5)]],
    constant Dispatch& p [[buffer(6)]],uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float split[2*CrossPartial];
    const uint row=group.y,head=group.x,slot=selected[row/p.origin];
    const uint stride=p.heads*128,stripe=row*p.heads+head,n=state[slot].stopped ? 0 : slots[slot].frames;
    auto dest=partials+(stripe*p.extent+group.z)*CrossPartial;
    const uint parts=4/p.extent,a=(n*group.z)/p.extent,b=(n*(group.z+1))/p.extent;
    const uint first=a+(b-a)*simd/parts,last=a+(b-a)*(simd+1)/parts;
    const auto k=reinterpret_cast<device const float*>(arena+slots[slot].cross_key)+head*128;
    const auto v=reinterpret_cast<device const float*>(arena+slots[slot].cross_value)+head*128;
    float max_s=-INFINITY,mass=0,weighted[4]={};
    full_cross_moments(q+stripe*128,k,v,nullptr,0u,0.0f,stride,first,last,p.scale,lane,max_s,mass,weighted);
    if (parts==1) {
        if (lane==0) {dest[0]=max_s;dest[1]=mass;}
        for (uint i=0;i<4;++i) dest[2+lane+i*32]=weighted[i];
        return;
    }
    auto here=split+simd*CrossPartial;
    if (lane==0) {here[0]=max_s;here[1]=mass;}
    for (uint i=0;i<4;++i) here[2+lane+i*32]=weighted[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd!=0) return;
    const float peak=max(split[0],split[CrossPartial]);
    const float w0=split[1]>0 ? exp(split[0]-peak) : 0;
    const float w1=split[CrossPartial+1]>0 ? exp(split[CrossPartial]-peak) : 0;
    if (lane==0) {dest[0]=peak;dest[1]=w0*split[1]+w1*split[CrossPartial+1];}
    for (uint i=0;i<4;++i) {
        const uint col=2+lane+32*i;
        dest[col]=w0*split[col]+w1*split[CrossPartial+col];
    }
}

kernel void decode_cross_partial_exact(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]],
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]],
    device const uint* selected [[buffer(4)]],device float* partials [[buffer(5)]],
    constant Dispatch& p [[buffer(6)]],uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint row=group.y,head=group.x,slot=selected[row/p.origin],partition=2*group.z+simd;
    const uint stripe=row*p.heads+head,n=state[slot].stopped ? 0 : slots[slot].frames;
    const uint part=(n+3)/4,first=min(n,part*partition),last=min(n,first+part);
    const auto k=reinterpret_cast<device const float*>(arena+slots[slot].cross_key)+head*128;
    const auto v=reinterpret_cast<device const float*>(arena+slots[slot].cross_value)+head*128;
    float peak=-INFINITY,mass=0,weighted[4]={};
    full_cross_moments(q+stripe*128,k,v,nullptr,0u,0.0f,p.heads*128,first,last,p.scale,lane,peak,mass,weighted);
    auto dest=partials+(stripe*4+partition)*CrossPartial;
    if (lane==0) {dest[0]=peak;dest[1]=mass;}
    for (uint i=0;i<4;++i) dest[2+lane+i*32]=weighted[i];
}

kernel void decode_cross_merge(device const float* partials [[buffer(0)]],device float* output [[buffer(1)]],
    constant Dispatch& p [[buffer(2)]],uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint stripe=group.y*p.heads+group.x;
    auto input=partials+stripe*p.extent*CrossPartial;
    float peak=-INFINITY,total=0,weights[4];
    for (uint s=0;s<p.extent;++s) if (input[s*CrossPartial+1]>0) peak=max(peak,input[s*CrossPartial]);
    for (uint s=0;s<p.extent;++s) {
        const float mass=input[s*CrossPartial+1];
        weights[s]=mass>0 ? exp(input[s*CrossPartial]-peak) : 0;
        total+=mass*weights[s];
    }
    for (uint i=0;i<4;++i) {
        const uint col=lane+32*i;
        float moment=0;
        for (uint s=0;s<p.extent;++s) moment+=weights[s]*input[s*CrossPartial+2+col];
        output[stripe*128+col]=total>0 ? moment/total : 0;
    }
}

kernel void decode_self_pair(device const float* query [[buffer(0)]],device const uchar* arena [[buffer(1)]],
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]],
    device float* output [[buffer(4)]],device const uint* selected [[buffer(5)]],constant Dispatch& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[2*4*CrossPartial];
    const uint slot=selected[group.y/p.origin],head=group.x;
    const uint offset=(group.y*p.heads+2*head)*128,stride=p.kv_heads*128;
    const auto keys=reinterpret_cast<device const half*>(arena+slots[slot].key)+head*128;
    const auto values=reinterpret_cast<device const half*>(arena+slots[slot].value)+head*128;
    const uint count=state[slot].stopped ? 0 : state[slot].position+group.y%p.origin+1;
    const uint part=(count+3)/4,first=min(count,part*simd),last=min(count,first+part);
    float q0[4],q1[4],v0[4]={},v1[4]={};
    float peak0=-INFINITY,peak1=-INFINITY,mass0=0,mass1=0;
    for (uint i=0;i<4;++i) {q0[i]=query[offset+lane+32*i];q1[i]=query[offset+128+lane+32*i];}
    for (uint base=first;base<last;base+=8) {
        const uint n=min(last-base,8u);
        float a[8],b[8],max0=peak0,max1=peak1;
        for (uint j=0;j<n;++j) {
            const auto k=keys+uint64_t(base+j)*stride;
            float a0=0,a1=0;
            #pragma unroll
            for (uint i=0;i<4;++i) {
                const float key=float(k[lane+32*i]);
                a0+=q0[i]*key;a1+=q1[i]*key;
            }
            a[j]=simd_sum(a0)*p.scale;b[j]=simd_sum(a1)*p.scale;
            max0=max(max0,a[j]);max1=max(max1,b[j]);
        }
        const float weight0=mass0>0 ? exp(peak0-max0) : 0,weight1=mass1>0 ? exp(peak1-max1) : 0;
        mass0*=weight0;mass1*=weight1;
        for (uint i=0;i<4;++i) {v0[i]*=weight0;v1[i]*=weight1;}
        for (uint j=0;j<n;++j) {
            const float s0=exp(a[j]-max0),s1=exp(b[j]-max1);
            mass0+=s0;mass1+=s1;
            const auto v=values+uint64_t(base+j)*stride;
            #pragma unroll
            for (uint i=0;i<4;++i) {
                const float value=float(v[lane+32*i]);
                v0[i]+=s0*value;v1[i]+=s1*value;
            }
        }
        peak0=max0;peak1=max1;
    }
    auto dst0=scratch+simd*CrossPartial;
    auto dst1=dst0+4*CrossPartial;
    if (lane==0) {dst0[0]=peak0;dst0[1]=mass0;dst1[0]=peak1;dst1[1]=mass1;}
    for (uint i=0;i<4;++i) {dst0[2+lane+32*i]=v0[i];dst1[2+lane+32*i]=v1[i];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd>=2) return;
    const auto data=scratch+simd*4*CrossPartial;
    float max_s=-INFINITY,mass=0,weight[4];
    for (uint j=0;j<4;++j) max_s=max(max_s,data[j*CrossPartial]);
    for (uint j=0;j<4;++j) {
        const float l=data[j*CrossPartial+1];
        weight[j]=l>0 ? exp(data[j*CrossPartial]-max_s) : 0;
        mass+=l*weight[j];
    }
    for (uint i=0;i<4;++i) {
        const uint col=lane+32*i;
        float sum=0;
        for (uint j=0;j<4;++j) sum+=weight[j]*data[j*CrossPartial+2+col];
        output[offset+simd*128+col]=mass>0 ? sum/mass : 0;
    }
}

// Same four contiguous partitions and merge order as decode_cross, using
// the unrolled 128-wide score loop from the split path.
kernel void decode_cross_128(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]],
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]],
    device float* output [[buffer(4)]],device const uint* selected [[buffer(5)]],
    device const float* gamma [[buffer(6)]],constant Dispatch& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot=selected[group.y/p.origin],head=group.x,stripe=group.y*p.heads+head;
    const uint n=state[slot].stopped ? 0 : slots[slot].frames;
    const uint part=(n+3)/4,first=min(n,part*sg),last=min(n,first+part);
    const auto k=reinterpret_cast<device const float*>(arena+slots[slot].cross_key)+head*128;
    const auto v=reinterpret_cast<device const float*>(arena+slots[slot].cross_value)+head*128;
    float peak=-INFINITY,mass=0,weighted[4]={};
    full_cross_moments(q+stripe*128,k,v,gamma,p.flags,p.epsilon,p.heads*128,first,last,p.scale,lane,peak,mass,weighted);
    threadgroup float stage[4*CrossPartial];
    auto here=stage+sg*CrossPartial;
    if (!lane) {here[0]=peak;here[1]=mass;}
    for (uint i=0;i<4;++i) here[2+lane+i*32]=weighted[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float maximum=-INFINITY,total=0,weights[4];
    for (uint j=0;j<4;++j) maximum=max(maximum,stage[j*CrossPartial]);
    for (uint j=0;j<4;++j) {
        const float m=stage[j*CrossPartial+1];
        weights[j]=m>0 ? exp(stage[j*CrossPartial]-maximum) : 0;
        total+=m*weights[j];
    }
    for (uint i=lane;i<128;i+=32) {
        float value=0;
        for (uint j=0;j<4;++j) value+=weights[j]*stage[j*CrossPartial+2+i];
        output[stripe*128+i]=total>0 ? value/total : 0;
    }
}
