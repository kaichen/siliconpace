#include "norm_rope.metal"

template<class Value>
inline void online_attention(device const float* query, device const Value* keys,
    device const Value* values, device float* out, constant Dispatch& p,
    uint group, uint lane, uint length) {
    const uint head=group%p.heads, row=group/p.heads, hd=p.head_dim;
    const uint kv_head=head/(p.heads/p.kv_heads), stride=p.kv_heads*hd;
    query+=group*hd;
    keys+=kv_head*hd;values+=kv_head*hd;
    float q[5], accum[5]={0,0,0,0,0};
    for (uint i=0;i<5;++i) q[i]=lane+32*i<hd ? query[lane+32*i] : 0;
    float peak=-INFINITY,total=0;
    const float scale=p.scale;
    for (uint base=0;base<length;base+=8) {
        const uint count=min(8u,length-base);
        float scores[8], next=peak;
        for (uint j=0;j<count;++j) {
            device const Value* key=keys+(base+j)*stride;
            float dot=0;
            for (uint i=0;i<5;++i) if (lane+32*i<hd) dot+=q[i]*float(key[lane+32*i]);
            scores[j]=simd_sum(dot)*scale;
            next=max(next,scores[j]);
        }
        const float old=total>0 ? exp(peak-next) : 0.0f;
        for (uint i=0;i<5;++i) accum[i]*=old;
        total*=old;
        for (uint j=0;j<count;++j) {
            const float prob=exp(scores[j]-next);
            total+=prob;
            device const Value* v=values+(base+j)*stride;
            for (uint i=0;i<5;++i) if (lane+32*i<hd) accum[i]+=prob*float(v[lane+32*i]);
        }
        peak=next;
    }
    for (uint i=0;i<5;++i) if (lane+32*i<hd)
        out[(row*p.heads+head)*hd+lane+32*i]=total>0 ? accum[i]/total : 0.0f;
}
kernel void flash_enc(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],device float* y [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    online_attention(q,k,v,y,p,group,lane,p.keys);
}
kernel void flash_cross(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],device float* y [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    online_attention(q,k,v,y,p,group,lane,p.keys);
}
kernel void flash_self_gqa(device const float* q [[buffer(0)]],device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],device float* y [[buffer(3)]],
    device const DecodeState* s [[buffer(4)]],constant Dispatch& p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    const uint length=s->stopped ? 0 : s->position+1+group/p.heads;
    online_attention(q,k,v,y,p,group,lane,length);
}
kernel void cross_pack(device const float* raw_key [[buffer(0)]],device const float* raw_value [[buffer(1)]],
    device const float* gamma [[buffer(2)]],device float* key [[buffer(3)]],
    device float* value [[buffer(4)]],constant Dispatch& p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    const uint offset=group*p.head_dim;
    const float scale=rms_scale(raw_key+offset,p.head_dim,p.epsilon,lane);
    for (uint i=lane;i<p.head_dim;i+=32) {
        key[offset+i]=(raw_key[offset+i]*scale)*gamma[i];
        value[offset+i]=raw_value[offset+i];
    }
}

template<class V, bool Cross>
inline void decode_attention(device const float* query,device const uchar* arena,
    device const CacheSlot* slots,device const DecodeState* state,device float* out,
    device const uint* selected,device const float* q_gamma,constant Dispatch& p,
    uint2 group,uint simd,uint lane,threadgroup float* stage) {
    const uint row=group.y,slot=selected[row/p.origin],head=group.x,hd=p.head_dim;
    out+=(row*p.heads+head)*hd;
    if (state[slot].stopped) {
        if (simd==0) for (uint i=lane;i<hd;i+=32) out[i]=0;
        return;
    }
    const uint count=Cross ? slots[slot].frames : state[slot].position+row%p.origin+1;
    const uint stride=p.kv_heads*hd, kv_head=head/(p.heads/p.kv_heads);
    query+=(row*p.heads+head)*hd;
    auto keys=reinterpret_cast<device const V*>(arena+(Cross ? slots[slot].cross_key : slots[slot].key))+kv_head*hd;
    auto values=reinterpret_cast<device const V*>(arena+(Cross ? slots[slot].cross_value : slots[slot].value))+kv_head*hd;
    const uint part=(count+3)/4;
    const uint first=min(count,part*simd),last=min(count,first+part);
    float q[5], moment[5]={};
    for (uint a=0;a<5;++a) q[a]=(lane+32*a<hd) ? query[lane+32*a] : 0;
    if (Cross && (p.flags & 1) && hd==128 && first<last) {
        float q4[4]={q[0],q[1],q[2],q[3]};
        rms_norm_head128(q4,q_gamma,p.epsilon,lane);
        for (uint a=0;a<4;++a) q[a]=q4[a];
    }
    float peak=-INFINITY,mass=0;
    for (uint start=first;start<last;start+=8) {
        const uint n=min(last-start,8u);
        float scores[8], next=peak;
        for (uint j=0;j<n;++j) {
            auto key=keys+(start+j)*stride;
            float sum=0;
            for (uint a=0;a<5;++a) if (lane+32*a<hd) sum+=q[a]*float(key[lane+32*a]);
            scores[j]=simd_sum(sum)*p.scale;
            next=max(next,scores[j]);
        }
        const float old=mass>0 ? exp(peak-next) : 0.0f;
        for (uint a=0;a<5;++a) moment[a]*=old;
        mass*=old;
        for (uint j=0;j<n;++j) {
            const float f=exp(scores[j]-next);
            mass+=f;
            auto value=values+(start+j)*stride;
            for (uint a=0;a<5;++a) if (lane+32*a<hd) moment[a]+=f*float(value[lane+32*a]);
        }
        peak=next;
    }
    if (lane==0) {stage[simd*162]=peak;stage[simd*162+1]=mass;}
    for (uint a=0;a<5;++a) if (lane+32*a<hd) stage[simd*162+2+lane+32*a]=moment[a];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd!=0) return;
    float maximum=-INFINITY;
    for (uint i=0;i<4;++i) maximum=max(maximum,stage[i*162]);
    float scale[4], total=0;
    for (uint i=0;i<4;++i) {
        scale[i]=stage[i*162+1]>0 ? exp(stage[i*162]-maximum) : 0.0f;
        total+=scale[i]*stage[i*162+1];
    }
    for (uint i=lane;i<hd;i+=32) {
        float value=0;
        for (uint j=0;j<4;++j) value+=scale[j]*stage[j*162+2+i];
        out[i]=total>0 ? value/total : 0.0f;
    }
}
#define BATCH_ATTENTION(NAME,TYPE,CROSS) \
kernel void NAME(device const float* q [[buffer(0)]],device const uchar* arena [[buffer(1)]], \
    device const CacheSlot* slots [[buffer(2)]],device const DecodeState* state [[buffer(3)]], \
    device float* output [[buffer(4)]],device const uint* selected [[buffer(5)]], \
    device const float* q_gamma [[buffer(6)]],constant Dispatch& p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]],uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float stage[4*162]; \
    decode_attention<TYPE,CROSS>(q,arena,slots,state,output,selected,q_gamma,p,group,simd,lane,stage); \
}
BATCH_ATTENTION(decode_self_gqa,half,false)
BATCH_ATTENTION(decode_cross,float,true)

kernel void cross_scatter(device const float* raw_key [[buffer(0)]],device const float* raw_value [[buffer(1)]],
    device const float* gamma [[buffer(2)]],device uchar* output [[buffer(3)]],
    device const CacheSlot* slots [[buffer(4)]],device const uint* row_start [[buffer(5)]],
    constant Dispatch& p [[buffer(6)]],uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row=group/p.heads,head=group%p.heads;
    uint slot=0;
    while (slot+1<p.rows && row>=row_start[slot+1]) ++slot;
    const uint frame=row-row_start[slot];
    const uint offset=(p.flags ? head*slots[slot].frames+frame : frame*p.heads+head)*p.head_dim;
    auto key=output+slots[slot].cross_key;
    auto value=output+slots[slot].cross_value;
    raw_key+=group*p.head_dim;raw_value+=group*p.head_dim;
    const float scale=rms_scale(raw_key,p.head_dim,p.epsilon,lane);
    for (uint i=lane;i<p.head_dim;i+=32) {
        const float k=(raw_key[i]*scale)*gamma[i];
        if (p.flags) {
            const uint dst=offset+lane*4+i/32;
            reinterpret_cast<device half*>(key)[dst]=half(k);
            reinterpret_cast<device half*>(value)[dst]=half(raw_value[i]);
        } else {
            reinterpret_cast<device float*>(key)[offset+i]=k;
            reinterpret_cast<device float*>(value)[offset+i]=raw_value[i];
        }
    }
}

kernel void flash_enc_tile(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],device float* y [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Tile=16;
    threadgroup float keys[Tile*160],values[Tile*160];
    const uint row=group.x*4+sg,head=group.y,d=p.head_dim,width=p.heads*d;
    q+=(row*width+head*d);y+=(row*width+head*d);
    k+=head*d;v+=head*d;
    float query[5], sums[5]={};
    for (uint i=0;i<5;++i)
        query[i]=row<p.keys && lane+i*32<d ? q[lane+i*32] : 0;
    float mass=0, peak=-INFINITY;
    for (uint base=0;base<p.keys;base+=Tile) {
        const uint count=min(Tile,p.keys-base);
        for (uint i=tid;i<count*d;i+=128) {
            const uint index=(base+i/d)*width+i%d;
            keys[i]=k[index];values[i]=v[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Retain Phase 1's eight-key update order.
        for (uint a=0;a<count;a+=8) {
            const uint valid=min(8u,count-a);
            float score[8],next=peak;
            for (uint j=0;j<valid;++j) {
                float dot=0;
                for (uint i=0;i<5;++i) if (lane+i*32<d)
                    dot+=query[i]*keys[(a+j)*d+lane+i*32];
                score[j]=simd_sum(dot)*p.scale;
                next=max(next,score[j]);
            }
            const float old=mass>0 ? exp(peak-next) : 0;
            mass*=old;
            for (uint i=0;i<5;++i) sums[i]*=old;
            for (uint j=0;j<valid;++j) {
                const float prob=exp(score[j]-next);
                mass+=prob;
                for (uint i=0;i<5;++i) if (lane+i*32<d)
                    sums[i]+=prob*values[(a+j)*d+lane+i*32];
            }
            peak=next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row<p.keys) for (uint i=0;i<5;++i) if (lane+i*32<d)
        y[lane+i*32]=mass>0 ? sums[i]/mass : 0;
}

template<uint HD,uint Queries,typename KV>
inline void enc_attention_tile(device const float* q,device const KV* k,device const KV* v,
    device float* y,constant Dispatch& p,Seq sequence,TileRef tile,uint head,uint sg,uint lane,uint tid,
    threadgroup KV* keys,threadgroup KV* values) {
    constexpr uint Tile=16,Parts=HD/32;
    const uint row=tile.row+sg,width=p.heads*HD,global=sequence.offset+row;
    const bool active=row<sequence.length && (p.extent==0 || (global>=p.origin && global-p.origin<p.extent));
    const uint channel=head*HD+lane;
    float query[Parts],sums[Parts]={};
    #pragma unroll
    for (uint i=0;i<Parts;++i)
        query[i]=active ? q[(global-p.origin)*width+channel+32*i] : 0;
    k+=sequence.offset*width+head*HD;
    v+=sequence.offset*width+head*HD;
    float mass=0,peak=-INFINITY;
    for (uint base=0;base<sequence.length;base+=Tile) {
        const uint count=min(Tile,sequence.length-base);
        for (uint i=tid;i<count*HD;i+=Queries*32) {
            const uint index=(base+i/HD)*width+i%HD;
            keys[i]=k[index];values[i]=v[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint a=0;a<count;a+=8) {
            const uint valid=min(8u,count-a);
            float score[8],next=peak;
            for (uint j=0;j<valid;++j) {
                float dot=0;
                #pragma unroll
                for (uint i=0;i<Parts;++i) dot+=query[i]*float(keys[(a+j)*HD+lane+32*i]);
                score[j]=simd_sum(dot)*p.scale;
                next=max(next,score[j]);
            }
            const float old=mass>0 ? exp(peak-next) : 0;
            mass*=old;
            for (uint i=0;i<Parts;++i) sums[i]*=old;
            for (uint j=0;j<valid;++j) {
                const float prob=exp(score[j]-next);
                mass+=prob;
                #pragma unroll
                for (uint i=0;i<Parts;++i) sums[i]+=prob*float(values[(a+j)*HD+lane+32*i]);
            }
            peak=next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) for (uint i=0;i<Parts;++i)
        y[(global-p.origin)*width+channel+32*i]=mass>0 ? sums[i]/mass : 0;
}

#define PACKED_ATTENTION(NAME,HD,QUERIES,KV) \
kernel void NAME(device const float* q [[buffer(0)]],device const KV* k [[buffer(1)]], \
    device const KV* v [[buffer(2)]],device float* y [[buffer(3)]],device const Seq* seqs [[buffer(4)]], \
    device const TileRef* tiles [[buffer(5)]],constant Dispatch& p [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup KV keys[16*HD],values[16*HD]; \
    const auto tile=tiles[group.x]; \
    enc_attention_tile<HD,QUERIES,KV>(q,k,v,y,p,seqs[tile.sequence],tile,group.y,sg,lane,tid,keys,values); \
}
PACKED_ATTENTION(enc_attn_160,160,8,float)
PACKED_ATTENTION(enc_attn_96,96,8,float)
PACKED_ATTENTION(enc_attn_96_half,96,8,half)
