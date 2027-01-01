#include "common.metal"

inline float attention_half_scale(float magnitude) {
    if (magnitude<=16384.0f) return 1.0f;
    int e;
    frexp(magnitude,e);
    return ldexp(1.0f,e-14);
}

// Sixteen rows of one head. Zero fill stays inside the threadgroup tile.
template<uint Width=160>
inline float stage_attention_head(device const float* x,uint head,uint step,uint rows,
    threadgroup half* tile,threadgroup float* peaks,uint tid,uint simd,uint lane) {
    constexpr uint Rows=16,Threads=128;
    float values[Rows*Width/Threads],peak=0;
    #pragma unroll
    for (uint i=0;i<Rows*Width/Threads;++i) {
        const uint index=tid+i*Threads,row=index/Width,col=index%Width;
        const float value=row<rows ? x[uint64_t(row)*step+head*Width+col] : 0.0f;
        values[i]=value;
        peak=max(peak,abs(value));
    }
    peak=simd_max(peak);
    if (lane==0) peaks[simd]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale=attention_half_scale(max(max(peaks[0],peaks[1]),max(peaks[2],peaks[3])));
    #pragma unroll
    for (uint i=0;i<Rows*Width/Threads;++i) tile[tid+i*Threads]=half(values[i]/scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scale;
}

template<bool Packed,uint Stride=160,bool Direct=false,uint Width=160>
inline void mma_attention(device const float* query,device const float* keys,device const float* values,
    device const half* packed,device const float* scales,device float* output,device const Seq* sequences,
    device const TileRef* tiles,constant Dispatch& p,uint2 group,uint tid,uint simd,uint lane,
    threadgroup half* q,threadgroup half* kv,threadgroup half* prob,
    threadgroup float* scores,threadgroup float* peaks) {
    constexpr uint Tile=16,Threads=128;
    const auto ref=tiles[group.x];
    const auto seq=sequences[ref.sequence];
    const uint head=group.y,stride=p.heads*Width,local=ref.row;
    const uint qrows=min(Tile,seq.length-local);
    const uint pack_base=((group.x-local/Tile)*p.heads+head);
    const uint qid=group.x*p.heads+head;
    device const half* qdev=nullptr;
    float qs;
    if constexpr (Direct) {
        qdev=packed+uint64_t(qid)*3*Tile*Width;
        qs=scales[qid*3];
    } else if constexpr (Packed) {
        auto src=reinterpret_cast<device const half4*>(packed+qid*3*Tile*Width);
        auto dst=reinterpret_cast<threadgroup half4*>(q);
        for (uint i=tid;i<Tile*Width/4;i+=Threads) dst[(i/(Width/4))*(Stride/4)+i%(Width/4)]=src[i];
        qs=scales[qid*3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        qs=stage_attention_head<Width>(query+uint64_t(seq.offset+local)*stride,head,stride,qrows,q,peaks,tid,simd,lane);
    }
    // Keep the PV fragments owned by each SIMD group in registers.
    simdgroup_float8x8 numerator[Width/16];
    #pragma unroll
    for (uint i=0;i<Width/16;++i) numerator[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    float row_max=-INFINITY,row_mass=0;
    const uint q0=(simd/2)*8,k0=(simd%2)*8,v0=(simd%2)*(Width/2);
    for (uint start=0;start<seq.length;start+=Tile) {
        const auto offset=uint64_t(seq.offset+start)*stride;
        const uint n=min(Tile,seq.length-start);
        const uint id=pack_base+(start/Tile)*p.heads;
        device const half* kdev=nullptr;
        float ks;
        if constexpr (Direct) {
            kdev=packed+uint64_t(id*3+1)*Tile*Width;
            ks=scales[id*3+1];
        } else if constexpr (Packed) {
            auto src=reinterpret_cast<device const half4*>(packed+(id*3+1)*Tile*Width);
            auto dst=reinterpret_cast<threadgroup half4*>(kv);
            for (uint i=tid;i<Tile*Width/4;i+=Threads) dst[(i/(Width/4))*(Stride/4)+i%(Width/4)]=src[i];
            ks=scales[id*3+1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            ks=stage_attention_head<Width>(keys+offset,head,stride,n,kv,peaks,tid,simd,lane);
        }
        auto dot=make_filled_simdgroup_matrix<float,8,8>(0);
        #pragma unroll
        for (uint i=0;i<Width;i+=8) {
            simdgroup_half8x8 qfrag,kfrag;
            if constexpr (Direct) {
                simdgroup_load(qfrag,qdev+q0*Width+i,Width);
                simdgroup_load(kfrag,kdev+k0*Width+i,Width,ulong2(0),true);
            } else {
                simdgroup_load(qfrag,q+q0*Stride+i,Stride);
                simdgroup_load(kfrag,kv+k0*Stride+i,Stride,ulong2(0),true);
            }
            simdgroup_multiply_accumulate(dot,qfrag,kfrag,dot);
        }
        simdgroup_store(dot,scores+q0*Tile+k0,Tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (Packed) {
            // Eight lanes own a row. Parallelize max and exp, retaining the
            // ascending key order of the FP32 denominator accumulation.
            const uint row=simd*4+lane/8,pair=lane&7,j=pair*2,base=row*Tile;
            const float scale=(qs*ks)*p.scale;
            const float s0=scores[base+j],s1=scores[base+j+1];
            const bool v0=row<qrows && j<n,v1=row<qrows && j+1<n;
            float high=max(row_max,max(v0?s0*scale:-INFINITY,v1?s1*scale:-INFINITY));
            #pragma unroll
            for (uint hop=1;hop<8;hop*=2) high=max(high,simd_shuffle(high,ushort(lane^hop)));
            const float old=row_mass>0 ? exp(row_max-high) : 0;
            const float a0=v0 ? exp(s0*scale-high) : 0;
            const float a1=v1 ? exp(s1*scale-high) : 0;
            prob[base+j]=half(a0);
            prob[base+j+1]=half(a1);
            row_mass*=old;
            #pragma unroll
            for (uint i=0;i<8;++i) {
                const ushort source=ushort((lane&~7u)+i);
                row_mass+=simd_shuffle(a0,source);
                row_mass+=simd_shuffle(a1,source);
            }
            row_max=high;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            scores[base+pair]=old;
            scores[base+pair+8]=row<qrows ? row_mass : 1.0f;
        } else if (tid<Tile) {
            float high=row_max;
            const float scale=(qs*ks)*p.scale;
            if (tid<qrows) for (uint j=0;j<n;++j) high=max(high,scores[tid*Tile+j]*scale);
            const float old=row_mass>0 ? exp(row_max-high) : 0;
            row_mass*=old;
            for (uint j=0;j<Tile;++j) {
                const float a=tid<qrows && j<n ? exp(scores[tid*Tile+j]*scale-high) : 0;
                prob[tid*Tile+j]=half(a);
                row_mass+=a;
            }
            row_max=high;
            // Reuse the consumed score row. Broadcast by matrix load so the
            // fragment layout need not be inferred from the SIMD lane.
            for (uint j=0;j<8;++j) {
                scores[tid*Tile+j]=old;
                scores[tid*Tile+8+j]=tid<qrows ? row_mass : 1.0f;
            }
        }
        device const half* vdev=nullptr;
        float vs;
        if constexpr (Direct) {
            vdev=packed+uint64_t(id*3+2)*Tile*Width;
            vs=scales[id*3+2];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if constexpr (Packed) {
            auto src=reinterpret_cast<device const half4*>(packed+(id*3+2)*Tile*Width);
            auto dst=reinterpret_cast<threadgroup half4*>(kv);
            for (uint i=tid;i<Tile*Width/4;i+=Threads) dst[(i/(Width/4))*(Stride/4)+i%(Width/4)]=src[i];
            vs=scales[id*3+2];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            vs=stage_attention_head<Width>(values+offset,head,stride,n,kv,peaks,tid,simd,lane);
        }
        simdgroup_float8x8 factor;
        simdgroup_load(factor,scores+q0*Tile,Tile);
        simdgroup_half8x8 p0,p1;
        simdgroup_load(p0,prob+q0*Tile,Tile);
        simdgroup_load(p1,prob+q0*Tile+8,Tile);
        #pragma unroll
        for (uint i=0;i<Width/2;i+=8) {
            simdgroup_half8x8 vlow,vhigh;
            if constexpr (Direct) {
                simdgroup_load(vlow,vdev+v0+i,Width);
                simdgroup_load(vhigh,vdev+8*Width+v0+i,Width);
            } else {
                simdgroup_load(vlow,kv+v0+i,Stride);
                simdgroup_load(vhigh,kv+8*Stride+v0+i,Stride);
            }
            auto weighted=make_filled_simdgroup_matrix<float,8,8>(0);
            simdgroup_multiply_accumulate(weighted,p0,vlow,weighted);
            simdgroup_multiply_accumulate(weighted,p1,vhigh,weighted);
            #pragma unroll
            for (uint j=0;j<2;++j) {
                const float acc=numerator[i/8].thread_elements()[j];
                numerator[i/8].thread_elements()[j]=acc*factor.thread_elements()[j]+weighted.thread_elements()[j]*vs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_float8x8 mass;
    simdgroup_load(mass,scores+q0*Tile+8,Tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q0>=qrows) return;
    auto dst=output+uint64_t(seq.offset+local+q0)*stride+head*Width+v0;
    auto staging=scores+simd*64;
    #pragma unroll
    for (uint i=0;i<Width/16;++i) {
        #pragma unroll
        for (uint j=0;j<2;++j) numerator[i].thread_elements()[j]/=mass.thread_elements()[j];
        if (q0+8<=qrows) {
            simdgroup_store(numerator[i],dst+8*i,stride);
        } else {
            // Only the last partial eight-row fragment needs masked writes.
            simdgroup_store(numerator[i],staging,8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j=lane;j<64;j+=32)
                if (q0+j/8<qrows) dst[(j/8)*stride+8*i+j%8]=staging[j];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void enc_attn_mma_160(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],device float* y [[buffer(3)]],
    device const Seq* sequences [[buffer(4)]],device const TileRef* tiles [[buffer(5)]],
    constant Dispatch& p [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half qt[2560],kv[2560],prob[256];
    threadgroup float scores[256],peaks[4];
    mma_attention<false>(q,k,v,nullptr,nullptr,y,sequences,tiles,p,group,tid,simd,lane,qt,kv,prob,scores,peaks);
}

kernel void enc_attn_mma_packed_160(device const half* packed [[buffer(0)]],device const float* scale [[buffer(1)]],
    device float* y [[buffer(2)]],device const Seq* sequences [[buffer(3)]],device const TileRef* tiles [[buffer(4)]],
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half qt[2560],kv[2560],prob[256];
    threadgroup float scores[256],peaks[4];
    mma_attention<true>(nullptr,nullptr,nullptr,packed,scale,y,sequences,tiles,p,group,tid,simd,lane,qt,kv,prob,scores,peaks);
}

kernel void enc_attn_mma_packed_96(device const half* packed [[buffer(0)]],device const float* scale [[buffer(1)]],
    device float* y [[buffer(2)]],device const Seq* sequences [[buffer(3)]],device const TileRef* tiles [[buffer(4)]],
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half qt[1536],kv[1536],prob[256];
    threadgroup float scores[256],peaks[4];
    mma_attention<true,96,false,96>(nullptr,nullptr,nullptr,packed,scale,y,sequences,tiles,p,group,tid,simd,lane,qt,kv,prob,scores,peaks);
}

kernel void enc_attn_mma_direct_160(device const half* packed [[buffer(0)]],device const float* scale [[buffer(1)]],
    device float* y [[buffer(2)]],device const Seq* sequences [[buffer(3)]],device const TileRef* tiles [[buffer(4)]],
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half prob[256];
    threadgroup float scores[256];
    mma_attention<true,160,true>(nullptr,nullptr,nullptr,packed,scale,y,sequences,tiles,p,group,tid,simd,lane,nullptr,nullptr,prob,scores,nullptr);
}

kernel void enc_attn_mma_padded_160(device const half* packed [[buffer(0)]],device const float* scale [[buffer(1)]],
    device float* y [[buffer(2)]],device const Seq* sequences [[buffer(3)]],device const TileRef* tiles [[buffer(4)]],
    constant Dispatch& p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half qt[16*168],kv[16*168],prob[256];
    threadgroup float scores[256],peaks[4];
    mma_attention<true,168>(nullptr,nullptr,nullptr,packed,scale,y,sequences,tiles,p,group,tid,simd,lane,qt,kv,prob,scores,peaks);
}

template<uint Width>
kernel void enc_attn_pack(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],device half* packed [[buffer(3)]],device float* scale [[buffer(4)]],
    device const Seq* sequences [[buffer(5)]],device const TileRef* tiles [[buffer(6)]],constant Dispatch& p [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half temp[(16*Width)];
    threadgroup float peaks[4];
    const auto ref=tiles[group.x];
    const auto seq=sequences[ref.sequence];
    const uint stride=p.heads*Width, id=(group.x*p.heads+group.y)*3+group.z;
    const auto input=(group.z==0?q:group.z==1?k:v)+uint64_t(seq.offset+ref.row)*stride;
    const float factor=stage_attention_head<Width>(input,group.y,stride,min(16u,seq.length-ref.row),temp,peaks,tid,simd,lane);
    for (uint i=tid;i<(16*Width)/4;i+=128)
        reinterpret_cast<device half4*>(packed+id*(16*Width))[i]=reinterpret_cast<threadgroup half4*>(temp)[i];
    if (tid==0) scale[id]=factor;
}

#define PACK_HEAD(N) \
template [[host_name("enc_attn_pack_" #N)]] kernel void enc_attn_pack<N>(device const float*,device const float*, \
    device const float*,device half*,device float*,device const Seq*,device const TileRef*,constant Dispatch&,uint3,uint,uint,uint);
PACK_HEAD(96)
PACK_HEAD(160)
#undef PACK_HEAD
