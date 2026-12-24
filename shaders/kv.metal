#include "norm_rope.metal"

template<uint Format>
inline constexpr uint kv_block_bytes() { return Format==8 ? 34 : 18; }

template<uint Format>
inline void store_kv_block(device uchar* block,float value,uint lane) {
    const float maximum=simd_max(abs(value));
    float d, inverse;
    if constexpr (Format==8) {
        d=maximum/127.0f;
        inverse=d!=0.0f ? 1.0f/d : 0.0f;
        reinterpret_cast<device char*>(block+2)[lane]=char(clamp(int(round(value*inverse)),-127,127));
    } else {
        const uint first=simd_min(abs(value)==maximum ? lane : 32u);
        d=simd_shuffle(value,ushort(first))/-8.0f;
        inverse=d!=0.0f ? 1.0f/d : 0.0f;
        const uint code=uint(clamp(int(value*inverse+8.5f),0,15));
        const uint high=simd_shuffle(code,ushort((lane&15)+16));
        if (lane<16) block[2+lane]=uchar(code|(high<<4));
    }
    if (lane==0) *reinterpret_cast<device half*>(block)=half(d);
}

template<uint Format>
inline float load_kv(device const uchar* row,uint block_index,uint lane) {
    if constexpr (Format==1) return float(reinterpret_cast<device const half*>(row)[block_index*32+lane]);
    else {
        const auto block=row+block_index*kv_block_bytes<Format>();
        const float d=simd_broadcast(float(*reinterpret_cast<device const half*>(block)),0);
        if constexpr (Format==8) return d*float(reinterpret_cast<device const char*>(block+2)[lane]);
        else return d*float(int((block[2+(lane&15)]>>((lane>>4)*4))&15)-8);
    }
}

template<uint Format>
inline void pack_cross(device const float* raw_k,device const float* raw_v,device const float* gamma,
    device uchar* keys,device uchar* values,constant Dispatch& p,uint group,uint lane) {
    const uint width=p.head_dim;
    raw_k+=group*width;raw_v+=group*width;
    constexpr uint Bytes=kv_block_bytes<Format>();
    const uint blocks=width/32;
    keys+=group*blocks*Bytes;values+=group*blocks*Bytes;
    const float norm=rms_scale(raw_k,width,p.epsilon,lane);
    for (uint block=0;block<blocks;++block) {
        const uint i=block*32+lane;
        store_kv_block<Format>(keys+block*Bytes,(raw_k[i]*norm)*gamma[i],lane);
        store_kv_block<Format>(values+block*Bytes,raw_v[i],lane);
    }
}

#define CROSS_PACK_KV(NAME,FMT) \
kernel void NAME(device const float* k [[buffer(0)]],device const float* v [[buffer(1)]], \
    device const float* gamma [[buffer(2)]],device uchar* out_k [[buffer(3)]],device uchar* out_v [[buffer(4)]], \
    constant Dispatch& p [[buffer(5)]],uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) { \
    pack_cross<FMT>(k,v,gamma,out_k,out_v,p,group,lane); \
}
CROSS_PACK_KV(cross_pack_kv_q8,8)
CROSS_PACK_KV(cross_pack_kv_q4,2)

template<uint Format>
inline void rope_page(device float* q,device const float* k,device const float* v,device const float* qnorm,
    device const float* knorm,device uchar* arena,device const CacheSlot* caches,device const DecodeState* states,
    device const uint* selected,device const ulong* page_offsets,constant Dispatch& p,uint2 group,uint lane) {
    const uint row=group.y,slot=selected[row/p.origin],hd=p.head_dim,pos=states[slot].position+row%p.origin;
    if (states[slot].stopped) return;
    const bool query=group.x<p.heads;
    const uint head=query ? group.x : group.x-p.heads;
    const uint width=query ? p.heads : p.kv_heads;
    const uint at=(row*width+head)*hd;
    if (query) q+=at;
    else {k+=at;v+=at;}
    const auto src=query ? q : k;
    const auto gamma=query ? qnorm : knorm;
    const float norm=rms_scale(src,hd,p.epsilon,lane);
    if (query || Format==1) {
        device half* keys=nullptr;
        device half* values=nullptr;
        if (!query) {
            const auto page=page_offsets[caches[slot].reserved+pos/16];
            const uint offset=((pos&15)*p.kv_heads+head)*hd;
            keys=reinterpret_cast<device half*>(arena+page+caches[slot].key)+offset;
            values=reinterpret_cast<device half*>(arena+page+caches[slot].value)+offset;
        }
        for (uint i=lane;i<hd/2;i+=32) {
            const float l=(src[i]*norm)*gamma[i],r=(src[i+hd/2]*norm)*gamma[i+hd/2];
            const float angle=float(pos)*pow(p.theta,-2.0f*float(i)/float(hd));
            const float cs=cos(angle),sn=sin(angle);
            const float a=l*cs-r*sn,b=l*sn+r*cs;
            if (query) {q[i]=a;q[i+hd/2]=b;}
            else {keys[i]=half(a);keys[i+hd/2]=half(b);values[i]=half(v[i]);values[i+hd/2]=half(v[i+hd/2]);}
        }
    } else {
        const auto page=page_offsets[caches[slot].reserved+pos/16];
        const uint stride=hd/32*34,offset=((pos&15)*p.kv_heads+head)*stride;
        auto keys=arena+page+caches[slot].key+offset;
        auto values=arena+page+caches[slot].value+offset;
        for (uint i=lane;i<hd/2;i+=32) {
            const float l=(src[i]*norm)*gamma[i],r=(src[i+hd/2]*norm)*gamma[i+hd/2];
            const float angle=float(pos)*pow(p.theta,-2.0f*float(i)/float(hd));
            const float cs=cos(angle),sn=sin(angle);
            const uint b=i/32,half_blocks=hd/64;
            store_kv_block<8>(keys+b*34,l*cs-r*sn,lane);
            store_kv_block<8>(keys+(b+half_blocks)*34,l*sn+r*cs,lane);
            store_kv_block<8>(values+b*34,v[i],lane);
            store_kv_block<8>(values+(b+half_blocks)*34,v[i+hd/2],lane);
        }
    }
}

#define ROPE_PAGE(NAME,FMT) \
kernel void NAME(device float* q [[buffer(0)]],device const float* k [[buffer(1)]],device const float* v [[buffer(2)]], \
    device const float* qnorm [[buffer(3)]],device const float* knorm [[buffer(4)]],device uchar* arena [[buffer(5)]], \
    device const CacheSlot* caches [[buffer(6)]],device const DecodeState* states [[buffer(7)]], \
    device const uint* selected [[buffer(8)]],device const ulong* pages [[buffer(9)]],constant Dispatch& p [[buffer(10)]], \
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) { \
    rope_page<FMT>(q,k,v,qnorm,knorm,arena,caches,states,selected,pages,p,group,lane); \
}
ROPE_PAGE(dec_rope_page_f16,1)
ROPE_PAGE(dec_rope_page_q8,8)

template<uint Format,bool Cross>
inline device const uchar* cache_row(device const uchar* arena,device const ulong* pages,CacheSlot slot,
    uint pos,uint head,uint heads,bool value) {
    constexpr uint Bytes=Format==1 ? 128*2 : 4*kv_block_bytes<Format>();
    if constexpr (Cross) return arena+(value ? slot.cross_value : slot.cross_key)+(pos*heads+head)*Bytes;
    else return arena+pages[slot.reserved+pos/16]+(value ? slot.value : slot.key)+((pos&15)*heads+head)*Bytes;
}

template<uint Format,bool Cross>
inline void attn_kv(device const float* q,device const uchar* arena,device const CacheSlot* slots,
    device const DecodeState* states,device float* result,device const uint* selected,device const ulong* pages,
    constant Dispatch& p,uint2 group,uint sg,uint lane,threadgroup float* merge) {
    constexpr uint Queries=Cross ? 1 : 2,HD=128,Segments=4,Partial=HD+2;
    const uint row=group.y,slot=selected[row/p.origin],head=group.x*Queries;
    const auto state=states[slot];
    result+=(row*p.heads+head)*HD;
    if (state.stopped) {
        if (sg==0) for (uint i=lane;i<Queries*HD;i+=32) result[i]=0;
        return;
    }
    q+=(row*p.heads+head)*HD;
    const auto cache=slots[slot];
    const uint count=Cross ? cache.frames : state.position+row%p.origin+1;
    const uint part=(count+Segments-1)/Segments;
    const uint first=min(count,part*sg),last=min(count,first+part);
    float query[Queries][4],sum[Queries][4]={},mass[Queries]={},peak[Queries];
    for (uint branch=0;branch<Queries;++branch) {
        peak[branch]=-INFINITY;
        for (uint i=0;i<4;++i) query[branch][i]=q[branch*HD+i*32+lane];
    }
    for (uint start=first;start<last;start+=8) {
        const uint valid=min(last-start,8u);
        float scores[Queries][8],next[Queries];
        for (uint branch=0;branch<Queries;++branch) next[branch]=peak[branch];
        for (uint pos=0;pos<valid;++pos) {
            auto keys=cache_row<Format,Cross>(arena,pages,cache,start+pos,group.x,p.kv_heads,false);
            float dots[Queries]={};
            for (uint i=0;i<4;++i) {
                const float key=load_kv<Format>(keys,i,lane);
                for (uint branch=0;branch<Queries;++branch) dots[branch]+=query[branch][i]*key;
            }
            for (uint branch=0;branch<Queries;++branch) {
                scores[branch][pos]=simd_sum(dots[branch])*p.scale;
                next[branch]=max(next[branch],scores[branch][pos]);
            }
        }
        for (uint branch=0;branch<Queries;++branch) {
            const float old=mass[branch]>0 ? exp(peak[branch]-next[branch]) : 0.0f;
            mass[branch]*=old;
            for (uint i=0;i<4;++i) sum[branch][i]*=old;
            peak[branch]=next[branch];
        }
        for (uint pos=0;pos<valid;++pos) {
            auto values=cache_row<Format,Cross>(arena,pages,cache,start+pos,group.x,p.kv_heads,true);
            float probability[Queries];
            for (uint branch=0;branch<Queries;++branch) {
                probability[branch]=exp(scores[branch][pos]-peak[branch]);
                mass[branch]+=probability[branch];
            }
            for (uint i=0;i<4;++i) {
                const float value=load_kv<Format>(values,i,lane);
                for (uint branch=0;branch<Queries;++branch) sum[branch][i]+=probability[branch]*value;
            }
        }
    }
    for (uint branch=0;branch<Queries;++branch) {
        auto local=merge+(branch*Segments+sg)*Partial;
        if (lane==0) {local[0]=peak[branch];local[1]=mass[branch];}
        for(uint i=0;i<4;++i) local[2+i*32+lane]=sum[branch][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg!=0) return;
    for (uint branch=0;branch<Queries;++branch) {
        auto acc=merge+branch*Segments*Partial;
        float maximum=-INFINITY;
        for (uint i=0;i<Segments;++i) maximum=max(maximum,acc[i*Partial]);
        float scale[Segments],total=0;
        for (uint i=0;i<Segments;++i) {
            scale[i]=acc[i*Partial+1]>0 ? exp(acc[i*Partial]-maximum) : 0;
            total+=scale[i]*acc[i*Partial+1];
        }
        for (uint i=lane;i<HD;i+=32) {
            float value=0;
            for (uint j=0;j<Segments;++j) value+=scale[j]*acc[j*Partial+2+i];
            result[branch*HD+i]=total>0 ? value/total : 0;
        }
    }
}

#define ATTENTION_KV(NAME,FMT,CROSS) \
kernel void NAME(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]], \
    device const CacheSlot* cache [[buffer(2)]],device const DecodeState* states [[buffer(3)]],device float* y [[buffer(4)]], \
    device const uint* selected [[buffer(5)]],device const ulong* pages [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[(CROSS ? 1 : 2)*4*130]; \
    attn_kv<FMT,CROSS>(q,arena,cache,states,y,selected,pages,p,group,sg,lane,scratch); \
}
ATTENTION_KV(dec_attn_self_f16,1,false)
ATTENTION_KV(dec_attn_self_q8,8,false)
ATTENTION_KV(dec_attn_cross_q8,8,true)
ATTENTION_KV(dec_attn_cross_q4,2,true)
