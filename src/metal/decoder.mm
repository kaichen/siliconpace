#include "app_paths.hpp"
#include "decoder.hpp"
#include "bench/counters.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace flash {
namespace {
// Check complete token cycles only at a wave boundary. Never edit generated IDs.
bool looping(std::span<const uint32_t> ids) {
    for (size_t period=1;period<=12;++period) {
        const size_t n=std::max<size_t>(24,8*period);
        if (ids.size()<n) break;
        const auto tail=ids.last(n);
        if (std::equal(tail.begin()+period,tail.end(),tail.begin())) return true;
    }
    return false;
}
}
Decoder::Decoder(const Device& d,const Pipelines& p,const Cohere& m,const Weights& w,
                 bool materialize_logits,KvMode mode,bool disable_fast_decode)
    : device_(d),pipes_(p),m_(m),w_(w),materialize_logits_(materialize_logits),
      mode_(mode),disable_fast_decode_(disable_fast_decode) {
    if (m.d==1280) if (const auto* path=app_env("FULL_DECODE_TRACE");path && *path) {
        decision_trace_.open(path);
        if (!decision_trace_) throw std::runtime_error("cannot open Full decoder decision trace");
    }
}
size_t Decoder::cross_bytes(uint32_t frames) const {
    const size_t row=paged() ? m_.e/32*(mode_==KvMode::b4 ? 34 : 18) : m_.e*(mode_==KvMode::f16 ? 2 : 4);
    return 2*m_.decoder.size()*frames*row;
}
CrossCache::Layer Decoder::cross_layer(const Arena& arena,const CrossCache& cache,size_t layer) const {
    if (!paged()) return cache.layers.at(layer);
    const auto memory=arena.lease(cache.lease);
    const auto side=cross_bytes(cache.frames)/(2*m_.decoder.size());
    return {memory.sub(2*layer*side,side),memory.sub((2*layer+1)*side,side)};
}
CrossCache Decoder::allocate_cross(Arena& arena,uint32_t frames) const {
    CrossCache cache{.layers={},.frames=frames};
    if (paged()) {
        cache.lease=arena.acquire(cross_bytes(frames),ArenaUse::cross_kv);
        return cache;
    }
    const auto side=cross_bytes(frames)/(2*m_.decoder.size());
    for (size_t i=0;i<m_.decoder.size();++i)
        cache.layers.push_back({arena.take(side),arena.take(side)});
    return cache;
}
double Decoder::prepare_bounded(Arena& arena,Buffer encoded,std::span<const Seq> sequences,
                                std::span<const CrossCache> caches) const {
    constexpr uint32_t Panel=64;
    const auto mark=arena.mark();
    arena.category(ArenaUse::cross_setup);
    const auto bridge=arena.floats(Panel*m_.e),key=arena.floats(Panel*m_.e),value=arena.floats(Panel*m_.e);
    const auto kernel=mode_==KvMode::b4 ? "cross_pack_kv_q8" : "cross_pack_kv_q4";
    const size_t packed_row=m_.e/32*(mode_==KvMode::b4 ? 34 : 18);
    Commands cmd(device_,pipes_);
    Dispatch p{};
    p.head_dim=m_.a;p.epsilon=m_.dec_eps;
    for (size_t i=0;i<sequences.size();++i) {
        const auto seq=sequences[i];
        const auto& cache=caches[i];
        if (cache.frames!=seq.length) throw std::runtime_error("cross cache length differs from source sequence");
        for (uint32_t at=0;at<seq.length;at+=Panel) {
            const uint32_t rows=std::min(Panel,seq.length-at);
            auto input=encoded.sub(size_t(seq.offset+at)*m_.d*4,size_t(rows)*m_.d*4);
            linear(cmd,w_,input,m_.bridge,bridge,rows);
            for (size_t layer=0;layer<m_.decoder.size();++layer) {
                const auto& l=m_.decoder[layer];
                linear(cmd,w_,bridge,l.ck,key,rows);linear(cmd,w_,bridge,l.cv,value,rows);
                const auto [k,v]=cross_layer(arena,cache,layer);
                const size_t offset=at*packed_row,size=rows*packed_row;
                cmd.groups(kernel,{key,value,w_.bind(l.ck_norm),k.sub(offset,size),v.sub(offset,size)},
                           MTLSizeMake(rows*m_.q_heads,1,1),32,&p,sizeof(p));
            }
        }
    }
    const auto ms=cmd.finish();
    arena.rewind(mark);
    return ms;
}
double Decoder::prepare(Arena& arena,Buffer encoded,const CrossCache& cache) const {
    if (mode_==KvMode::f16) {
        // Projection writes float. Scatter from scratch instead of projecting in place into a half cache.
        const auto* target=&cache;
        return prepare_batch(arena,encoded,{&target,1},arena.storage());
    }
    Commands cmd(device_,pipes_);
    auto bridge=arena.floats(size_t(cache.frames)*m_.e);
    linear(cmd,w_,encoded,m_.bridge,bridge,cache.frames);
    Dispatch p{};
    p.epsilon=m_.dec_eps;p.head_dim=m_.a;
    for (size_t i=0;i<m_.decoder.size();++i) {
        const auto& l=m_.decoder[i];
        const auto& [k,v]=cache.layers[i];
        linear(cmd,w_,bridge,l.ck,k,cache.frames);linear(cmd,w_,bridge,l.cv,v,cache.frames);
        cmd.groups("cross_pack",{k,v,w_.bind(l.ck_norm),k,v},MTLSizeMake(cache.frames*m_.q_heads,1,1),32,&p,sizeof(p));
    }
    return cmd.finish();
}
double Decoder::prepare_batch(Arena& scratch,Buffer encoded,std::span<const CrossCache* const> caches,
                              Buffer persistent,bool reuse_encoded) const {
    const auto count=uint32_t(caches.size());
    if (!count) return 0;
    auto row_table=scratch.take(size_t(count)*sizeof(uint32_t));
    auto targets=scratch.take(size_t(count)*sizeof(CacheSlot)*m_.decoder.size());
    auto* starts=static_cast<uint32_t*>(row_table.contents());
    auto* views=static_cast<CacheSlot*>(targets.contents());
    uint32_t rows=0;
    for (uint32_t slot=0;slot<count;++slot) {
        starts[slot]=rows;
        rows+=caches[slot]->frames;
        for (size_t layer=0;layer<m_.decoder.size();++layer) {
            const auto& cache=caches[slot]->layers[layer];
            if (cache.k.object!=persistent.object || cache.v.object!=persistent.object)
                throw std::runtime_error("cross KV must use the persistent slot pool");
            views[layer*count+slot]={0,0,cache.k.offset,cache.v.offset,caches[slot]->frames,0};
        }
    }
    auto bridge=scratch.floats(size_t(rows)*m_.e);
    // The hybrid upload is dead after the bridge dispatch. Its storage
    // can hold the projected keys while the bridge feeds all layers.
    const size_t elements=size_t(rows)*m_.e;
    auto key=reuse_encoded ? encoded.sub(0,elements*sizeof(float)) : scratch.floats(elements);
    auto value=scratch.floats(elements);
    Commands cmd(device_,pipes_);
    linear(cmd,w_,encoded,m_.bridge,bridge,rows);
    Dispatch p{};
    p.rows=count;p.heads=m_.q_heads;p.head_dim=m_.a;p.epsilon=m_.dec_eps;
    p.flags=mode_==KvMode::f16;
    for (size_t layer=0;layer<m_.decoder.size();++layer) {
        const auto& l=m_.decoder[layer];
        linear(cmd,w_,bridge,l.ck,key,rows);
        linear(cmd,w_,bridge,l.cv,value,rows);
        auto view=targets.sub(layer*count*sizeof(CacheSlot),count*sizeof(CacheSlot));
        cmd.groups("cross_scatter",{key,value,w_.bind(l.ck_norm),persistent,view,row_table},
                   MTLSizeMake(rows*m_.q_heads,1,1),32,&p,sizeof(p));
    }
    return cmd.finish();
}
DecodeResult Decoder::run(Arena& arena,const CrossCache& cache,std::span<const uint32_t> prompt,
                          uint32_t k_step,uint32_t max_new_tokens) const {
    auto results=run_batch(arena,{&cache,1},prompt,k_step,max_new_tokens);
    return std::move(results.front());
}
std::vector<DecodeResult> Decoder::run_batch(Arena& arena,std::span<const CrossCache> cross,
        std::span<const uint32_t> prompt,uint32_t k_step,uint32_t max_new_tokens) const {
    std::vector<CrossCache> slots(cross.begin(),cross.end());
    std::vector<DecodeResult> results(cross.size());
    bool sent=false;
    run_stream(arena,slots,prompt,k_step,max_new_tokens,
               [&](std::span<const uint32_t> free) {
                   if (sent) return size_t(0);
                   sent=true;
                   return free.size();
               },
               [&](uint32_t slot,DecodeResult result) {results[slot]=std::move(result);});
    return results;
}
namespace {
struct ArenaRewind {
    Arena& arena;
    size_t mark;
    ~ArenaRewind() { arena.rewind(mark); }
};
}
std::vector<float> Decoder::diagnostic_logits(Arena& arena,const CrossCache& cache,std::span<const uint32_t> prefix) const {
    ArenaRewind guard{arena,arena.mark()};
    std::vector<CrossCache> slots(mode_==KvMode::b4 ? 4 : mode_==KvMode::b8 ? 8 : 1);
    slots.front()=cache;
    std::vector<float> logits(m_.vocab);
    run_stream(arena,slots,prefix,1,1,[](auto){return 1;},[](uint32_t,DecodeResult){},logits);
    return logits;
}
std::vector<float> Decoder::diagnostic_step_logits(Arena& arena,const CrossCache& cache,
                                                   std::span<const uint32_t> prefix) const {
    ArenaRewind guard{arena,arena.mark()};
    const size_t slot_count=mode_==KvMode::b4 ? 4 : mode_==KvMode::b8 ? 8 : (pipes_.full_production() ? 2 : 1);
    std::vector<CrossCache> slots(slot_count);
    slots.front()=cache;
    std::vector<float> logits(m_.vocab);
    run_stream(arena,slots,prefix,1,2,[](auto){return 1;},[](uint32_t,DecodeResult){},{},{},logits);
    return logits;
}
void Decoder::run_stream(Arena& arena,std::span<CrossCache> cross,std::span<const uint32_t> prompt,
                         uint32_t k_step,uint32_t max_new_tokens,const Refill& refill,const Complete& complete,
                         std::span<float> prefill_logits,const GpuWindow& observe_gpu,
                         std::span<float> first_gen_logits) const {
    const uint32_t context=std::min(m_.max_ctx,m_.max_length);
    const uint32_t batch=uint32_t(cross.size());
    if (!batch || batch>(pipes_.adaptive() ? 64u : 32u) || prompt.empty() || prompt.size()>=context || k_step<1 || k_step>16)
        throw std::runtime_error("invalid decoder slots, prompt or K-step");
    const uint32_t pre=uint32_t(prompt.size());
    const auto limit=max_new_tokens ? std::min(context-pre,max_new_tokens) : context-pre;
    const bool bounded=paged();
    const bool materialize=materialize_logits_ || !prefill_logits.empty() || !first_gen_logits.empty();
    if (bounded && (!arena.unified() || m_.a!=128 || m_.q_heads!=2*m_.kv_heads || (batch!=4 && batch!=8)))
        throw std::runtime_error("paged KV requires the Nano B4 or B8 unified arena");
    const auto self_bytes=size_t(pre+limit)*m_.kv*sizeof(uint16_t);
    std::vector<std::vector<CrossCache::Layer>> self(batch);
    if (!bounded) for (auto& slot:self)
        for (size_t i=0;i<m_.decoder.size();++i) slot.push_back({arena.take(self_bytes),arena.take(self_bytes)});
    const auto states=arena.take(size_t(batch)*sizeof(DecodeState));
    const auto selection=arena.take(size_t(batch)*sizeof(uint32_t));
    const size_t ids_bytes=size_t(limit)*sizeof(uint32_t);
    const auto output=arena.take(ids_bytes*batch);
    const auto initial_ids=arena.take(prompt.size_bytes());
    const auto slot_table=arena.take(batch*m_.decoder.size()*sizeof(CacheSlot));
    auto* entries=static_cast<CacheSlot*>(slot_table.contents());
    auto* state=static_cast<DecodeState*>(states.contents());
    const auto memory=arena.storage();
    std::memcpy(initial_ids.contents(),prompt.data(),prompt.size_bytes());
    const auto max_pages=(context+15)/16;
    const size_t page_side=16*m_.kv*(mode_==KvMode::b4 ? 2 : 0)+
                           (mode_==KvMode::b8 ? 16*m_.kv/32*34 : 0);
    const size_t page_bytes=page_side*2*m_.decoder.size();
    std::vector<std::vector<uint32_t>> pages(batch);
    const auto page_table=bounded ? arena.take(size_t(batch)*max_pages*sizeof(uint64_t)) : w_.null();
    auto* offsets=static_cast<uint64_t*>(page_table.contents());
    auto refresh=[&](uint32_t slot,uint32_t end) {
        if (bounded) {
            while (pages[slot].size()<(end+15)/16)
                pages[slot].push_back(arena.acquire(page_bytes,ArenaUse::self_kv));
            for (size_t i=0;i<pages[slot].size();++i) offsets[slot*max_pages+i]=arena.lease(pages[slot][i]).offset;
        }
        for (size_t layer=0;layer<m_.decoder.size();++layer) {
            const auto cache=cross_layer(arena,cross[slot],layer);
            if (cache.k.object!=memory.object || cache.v.object!=memory.object)
                throw std::runtime_error("cross cache does not share the decoder arena");
            const size_t key=bounded ? 2*layer*page_side : self[slot][layer].k.offset;
            const size_t value=bounded ? (2*layer+1)*page_side : self[slot][layer].v.offset;
            entries[layer*batch+slot]={key,value,cache.k.offset,cache.v.offset,cross[slot].frames,slot*max_pages};
        }
    };
    auto release_pages=[&](uint32_t slot) {
        for (auto page:pages[slot]) arena.release(page);
        pages[slot].clear();
    };
    struct PagesGuard {
        Arena& arena;
        std::vector<std::vector<uint32_t>>& pages;
        ~PagesGuard() {
            for (auto& slot_pages:pages)
                for (auto page:slot_pages) arena.release(page);
        }
    } pages_guard{arena,pages};
    const bool full=!bounded && m_.d==1280 && m_.a==128 && m_.q_heads==2*m_.kv_heads;
    const bool production=(batch>1 || mode_==KvMode::f16) && pipes_.full_production();
    const bool paired_self=full && full_paired_self(production) && !disable_fast_decode_;
    const auto cross_splits=mode_!=KvMode::f16 && full && !disable_fast_decode_ ? full_cross_splits(production) : 1;
    const bool cross_exact=cross_splits==2 && full_cross_exact();
    const bool fused_cross=cross_splits==2 && !cross_exact && pipes_.full_decode()==FullDecodeRoute::split &&
        m_.decoder.front().ff.down.tensor->type==WeightType::q8_0;
    // Short Full requests benefit from distributing each head across four groups.
    const bool half_cross=mode_==KvMode::f16;
    const bool split_half=half_cross && full && !disable_fast_decode_ && batch<=4;
    const auto cross_threads=half_cross ? pipes_.get("decode_cross_fused_f16").maxTotalThreadsPerThreadgroup : 128u;
    const uint32_t cross_partials=split_half || cross_exact ? 4 : cross_splits;
    struct Work {Buffer x,h,q,k,v,gate,up,head,cross_partial;};
    auto work_for=[&](uint32_t rows,uint32_t slots) {
        arena.category(ArenaUse::decode);
        return Work{arena.floats(size_t(rows)*m_.e),arena.floats(size_t(rows)*m_.e),arena.floats(size_t(rows)*m_.e),
                    arena.floats(size_t(rows)*m_.kv),arena.floats(size_t(rows)*m_.kv),
                    arena.floats(size_t(rows)*m_.u),arena.floats(size_t(rows)*m_.u),
                    arena.take(size_t(slots)*(materialize ? m_.vocab*4 : (m_.vocab+31)/32*sizeof(HeadItem))),
                    cross_partials>1 && !fused_cross && rows==slots ? arena.floats(size_t(rows)*m_.q_heads*cross_partials*FullCrossPartialFloats) : Buffer{}};
    };

    auto step=[&](Commands& cmd,const Work& scratch,uint32_t slots,bool prefill) {
        const auto& [x,h,q,k,v,gate,up,head_output,cross_partial]=scratch;
        const uint32_t tokens=prefill ? pre : 1,rows=slots*tokens;
        const bool generation=!disable_fast_decode_ && !materialize && !prefill;
        const bool wide=generation && rows>=5 && rows<=32 && (pipes_.nano_throughput() ||
            (full && pipes_.full_decode()==FullDecodeRoute::split && !pipes_.full_production()));
        const bool fast_decode=(wide && pipes_.nano_mma()) || (!disable_fast_decode_ &&
            (bounded || (full && pipes_.full_decode()!=FullDecodeRoute::control && !prefill)));
        Dispatch p{};
        p.rows=rows;p.type=uint32_t(m_.emb.tensor->type);p.in_width=m_.e;
        p.weight_stride=row_bytes(m_.emb.tensor->type,m_.e);p.flags=prefill;p.origin=tokens;
        cmd.threads("embed_slots",{initial_ids,w_.bind(m_.emb),states,selection,x},size_t(rows)*m_.e,&p);
        p.flags=0;
        const bool low=generation && pipes_.low_decode() && rows<=4;
        const bool fused=fused_cross || (low && full && cross_splits==2 && !cross_exact &&
            m_.emb.tensor->type==WeightType::q4_0);
        const bool pair=paired_self || wide || (low && (!full || batch==1));
        const auto type=m_.emb.tensor->type;
        auto use_low=[&](Matrix m) {
            const auto format=m.tensor->type;
            return low && (format==WeightType::q8_0 || format==WeightType::q4_0 ||
                           format==WeightType::q3_k || format==WeightType::q4_k);
        };
        const bool low_head=use_low(m_.emb);
        Dispatch small{};
        small.rows=rows;small.epsilon=m_.dec_eps;small.scale=1;
        auto launch=[&](std::string_view name,Matrix matrix,uint32_t columns,std::initializer_list<Buffer> args,uint32_t flags=0) {
            const auto format=matrix.tensor->type;
            small.in_width=uint32_t(matrix.tensor->shape[0]);
            small.weight_stride=row_bytes(format,small.in_width);
            small.out_width=columns;small.flags=flags;
            const bool paired=format==WeightType::q4_0 && name!="low_gate_";
            const bool dense=name=="low_dense_";
            const uint32_t tile=dense ? (paired ? 8 : 4) : 16;
            const uint32_t threads=tile*(paired ? 16 : 32);
            cmd.groups(projection_name(name,format),args,MTLSizeMake((columns+tile-1)/tile,1,1),threads,&small,sizeof(small),
                       dense ? 0 : rows*m_.e*sizeof(float));
        };
        auto project=[&](Buffer src,Matrix matrix,Buffer dst,Buffer residual) {
            if (use_low(matrix)) {
                launch("low_dense_",matrix,matrix.rows,{src,w_.bind(matrix),w_.null(),residual,dst,states,selection},2);
                return;
            }
            linear(cmd,w_,src,matrix,dst,rows,nullptr,residual,1,0,true,false,fast_decode);
        };
        for (size_t i=0;i<m_.decoder.size();++i) {
            const auto& l=m_.decoder[i];
            const auto descriptors=slot_table.sub(i*batch*sizeof(CacheSlot),batch*sizeof(CacheSlot));
            if (use_low(l.q) && l.q.tensor->type==l.k.tensor->type && l.q.tensor->type==l.v.tensor->type) {
                small.origin=l.q.rows;small.extent=l.k.rows;
                launch("low_qkv_",l.q,l.q.rows+l.k.rows+l.v.rows,
                       {x,w_.bind(l.self_norm),w_.bind(l.q),w_.bind(l.k),w_.bind(l.v),q,k,v,states,selection});
            } else {
                rms(cmd,x,w_.bind(l.self_norm),h,rows,m_.e,m_.dec_eps);
                qkv_project(cmd,w_,h,l.q,l.k,l.v,q,k,v,rows,fast_decode);
            }
            p.heads=m_.q_heads;p.kv_heads=m_.kv_heads;p.head_dim=m_.a;
            p.epsilon=m_.dec_eps;p.theta=m_.dec_theta;p.scale=1.0f/std::sqrt(float(m_.a));
            if (bounded) {
                cmd.groups(mode_==KvMode::b4 ? "dec_rope_page_f16" : "dec_rope_page_q8",
                           {q,k,v,w_.bind(l.q_norm),w_.bind(l.k_norm),memory,descriptors,states,selection,page_table},
                           MTLSizeMake(m_.q_heads+m_.kv_heads,rows,1),32,&p,sizeof(p));
                cmd.groups(mode_==KvMode::b4 ? "dec_attn_self_f16" : "dec_attn_self_q8",
                           {q,memory,descriptors,states,h,selection,page_table},MTLSizeMake(m_.kv_heads,rows,1),128,&p,sizeof(p));
            } else {
                cmd.groups("decode_qk_rope_append",{q,k,v,w_.bind(l.q_norm),w_.bind(l.k_norm),memory,descriptors,states,selection},
                           MTLSizeMake(m_.q_heads+m_.kv_heads,rows,1),32,&p,sizeof(p));
                cmd.groups(pair?"decode_self_pair":"decode_self_gqa",
                           pair ? std::initializer_list<Buffer>{q,memory,descriptors,states,h,selection}
                                       : std::initializer_list<Buffer>{q,memory,descriptors,states,h,selection,w_.null()},
                           MTLSizeMake(pair?m_.kv_heads:m_.q_heads,rows,1),128,&p,sizeof(p));
            }
            project(h,l.out,x,x);
            if (use_low(l.cq)) launch("low_cross_",l.cq,l.cq.rows,{x,w_.bind(l.cross_norm),w_.bind(l.cq),q,states,selection});
            else {
                rms(cmd,x,w_.bind(l.cross_norm),h,rows,m_.e,m_.dec_eps);
                linear(cmd,w_,h,l.cq,q,rows,nullptr,{},1,0,true,false,fast_decode);
            }
            const bool fuse_cq=!bounded && m_.a==128 && (prefill || fused || cross_splits==1);
            if (!fuse_cq) rms(cmd,q,w_.bind(l.cq_norm),q,rows*m_.q_heads,m_.a,m_.dec_eps);
            p.kv_heads=m_.q_heads;
            p.flags=fuse_cq ? 1u : 0u;
            if (bounded) cmd.groups(mode_==KvMode::b4 ? "dec_attn_cross_q8" : "dec_attn_cross_q4",
                {q,memory,descriptors,states,h,selection,page_table},MTLSizeMake(m_.q_heads,rows,1),128,&p,sizeof(p));
            else if (!prefill && split_half) {
                cmd.groups("decode_cross_fused_f16",{q,memory,descriptors,states,selection,cross_partial,w_.bind(l.cq_norm)},
                           MTLSizeMake(m_.q_heads,rows,cross_partials),cross_threads>=256 ? 256 : 128,&p,sizeof(p));
                p.extent=cross_partials;
                cmd.groups("decode_cross_merge",{cross_partial,h},MTLSizeMake(m_.q_heads,rows,1),32,&p,sizeof(p));
            } else if (!prefill && (fused || mode_==KvMode::f16))
                cmd.groups(mode_==KvMode::f16 ? "decode_cross_fused_f16" : "decode_cross_fused",
                           {q,memory,descriptors,states,selection,h,w_.bind(l.cq_norm)},MTLSizeMake(m_.q_heads,rows,1),
                           half_cross && rows<=4 && cross_threads>=512 ? 512 :
                           half_cross && cmd.adaptive() && cross_threads>=256 ? 256 : 128,&p,sizeof(p));
            else if (!prefill && cross_splits>1) {
                p.flags=0;
                p.extent=cross_splits;
                cmd.groups(cross_exact?"decode_cross_partial_exact":"decode_cross_partial",{q,memory,descriptors,states,selection,cross_partial},
                           MTLSizeMake(m_.q_heads,rows,cross_splits),128/cross_splits,&p,sizeof(p));
                p.extent=cross_partials;
                cmd.groups("decode_cross_merge",{cross_partial,h},MTLSizeMake(m_.q_heads,rows,1),32,&p,sizeof(p));
            } else cmd.groups(mode_==KvMode::f16 ? "decode_cross_f16" : (low || wide) ? "decode_cross_128" : "decode_cross",
                              {q,memory,descriptors,states,h,selection,w_.bind(l.cq_norm)},MTLSizeMake(m_.q_heads,rows,1),128,&p,sizeof(p));
            p.flags=0;
            project(h,l.co,x,x);
            const auto& ff=l.ff;
            if (use_low(ff.gate) && ff.gate.tensor->type==ff.up.tensor->type) {
                launch("low_gate_",ff.gate,ff.gate.rows,
                       {x,w_.bind(ff.norm),w_.bind(ff.gate),w_.bind(ff.up),w_.bind(ff.gate_bias),
                        w_.bind(ff.up_bias,ff.up_bias_first*4),gate,states,selection},
                       (ff.gate_bias?1u:0u)|(ff.up_bias?2u:0u));
                if (use_low(ff.down)) launch("low_dense_",ff.down,ff.down.rows,
                       {gate,w_.bind(ff.down),w_.bind(ff.down_bias),x,x,states,selection},ff.down_bias?3u:2u);
                else linear(cmd,w_,gate,ff.down,x,rows,ff.down_bias,x,1,0,true,true);
            } else feed_forward(cmd,w_,l.ff,x,h,gate,up,rows,m_.e,m_.dec_eps,1,true,{},{},{},fast_decode);
        }
        p.out_width=m_.vocab;p.in_width=m_.e;p.extent=limit;p.rows=slots;p.flags=0;
        // Reuse one normalized vector across all Q8 vocabulary tiles.
        const bool normalized_head=type==WeightType::q8_0;
        if (prefill) {
            cmd.threads("gather_prompt_tail",{x,h},size_t(slots)*m_.e,&p);
            rms(cmd,h,w_.bind(m_.dec_norm),h,slots,m_.e,m_.dec_eps);
        } else if (!low_head || normalized_head) {
            rms(cmd,x,w_.bind(m_.dec_norm),h,slots,m_.e,m_.dec_eps);
        }
        const bool mma=slots>=16 && m_.e%32==0;
        if (!materialize) {
            const bool mma8=full && pipes_.full_decode()==FullDecodeRoute::head8 && slots>=8 && slots<16;
            const uint32_t columns=mma || mma8 ? 64 : 32,rows=mma ? 16 : mma8 ? 8 : 4;
            p.keys=(m_.vocab+columns-1)/columns;
            if (low_head) {
                p.epsilon=m_.dec_eps;
                cmd.groups(projection_name("low_head_",type),{normalized_head ? h : x,w_.bind(m_.dec_norm),w_.bind(m_.emb),head_output,states,selection},
                           MTLSizeMake(p.keys,1,1),256,&p,sizeof(p),normalized_head ? 0 : slots*m_.e*sizeof(float));
            } else {
                const auto name=projection_name(mma ? "head_tile_mma_" : mma8 ? "head_tile_mma8_" : "head_tile_max_",type);
                cmd.groups(name,{h,w_.bind(m_.emb),head_output},MTLSizeMake(p.keys,(slots+rows-1)/rows,1),
                           mma ? 64 : mma8 ? 128 : 256,&p,sizeof(p));
            }
            cmd.groups("head_finish",{head_output,states,output,selection},MTLSizeMake(slots,1,1),128,&p,sizeof(p));
            return;
        }
        if (mma) {
            dense(cmd,h,w_.bind(m_.emb),w_.null(),w_.null(),head_output,slots,m_.e,m_.vocab,m_.emb.tensor->type,0,1,true);
        } else {
            cmd.groups(projection_name("head_tile_",m_.emb.tensor->type),
                       {h,w_.bind(m_.emb),w_.null(),w_.null(),head_output},
                       MTLSizeMake((m_.vocab+3)/4,(slots+3)/4,1),128,&p,sizeof(p));
        }
        cmd.groups("head_reduce_advance",{head_output,states,output,selection},MTLSizeMake(slots,1,1),128,&p,sizeof(p));
    };
    std::vector<bool> live(batch,false);
    struct TraceAdmission {
        uint64_t index=0,refill_us=0;
        size_t simultaneous_cross_bytes=0;
    };
    std::vector<TraceAdmission> admissions(decision_trace_.is_open() ? batch : 0);
    std::vector<uint32_t> free,active;
    double gpu_ms=0;
    size_t residency_highwater=0;
    auto sample_residency=[&] {
        if (!bounded || arena.peak()<=residency_highwater) return;
        residency_highwater=arena.peak();
        if (auto* counts=Counters::current) counts->residency("nano_decode_arena_peak",w_.resident_bytes());
    };
    auto publish_slot=[&](uint32_t slot) {
        const auto& done=state[slot];
        if (done.stopped==3 || done.emitted>limit)
            throw std::runtime_error("nonfinite decoder logits or invalid result in slot "+std::to_string(slot));
        if (!admissions.empty()) {
            const auto& trace=admissions[slot];
            decision_trace_<<"{\"admission\":"<<trace.index<<",\"tokens\":"<<done.emitted
                           <<",\"decisions\":"<<done.decisions<<",\"end\":\""<<(done.stopped==1?"eos":done.stopped==2?"limit":"repeat")
                           <<"\",\"decoder_position\":"<<done.position<<",\"encoder_rows\":"<<cross[slot].frames
                           <<",\"cross_kv_bytes\":"<<cross_bytes(cross[slot].frames)
                           <<",\"refill_us\":"<<trace.refill_us
                           <<",\"simultaneous_cross_kv_bytes\":"<<trace.simultaneous_cross_bytes<<"}\n";
            if (!decision_trace_) throw std::runtime_error("cannot write Full decoder decision trace");
        }
        const auto* ids=static_cast<const uint32_t*>(output.sub(slot*ids_bytes,ids_bytes).contents());
        release_pages(slot);
        complete(slot,{{ids,ids+done.emitted},done.decisions,gpu_ms});
        live[slot]=false;
        gpu_ms=0;
    };
    while (true) {
        @autoreleasepool {
            free.clear();
            for (uint32_t slot=0;slot<batch;++slot) if (!live[slot]) free.push_back(slot);
            const bool trace_refill=!admissions.empty() && prefill_logits.empty() && first_gen_logits.empty() && !free.empty();
            const auto refill_start=trace_refill ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const auto admitted=free.empty() ? 0 : refill(free);
            const auto refill_us=trace_refill && admitted ?
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-refill_start).count() : 0;
            if (admitted>free.size()) throw std::runtime_error("decoder refill exceeded slot credits");
            if (admitted) {
                std::memcpy(selection.contents(),free.data(),admitted*sizeof(uint32_t));
                for (size_t j=0;j<admitted;++j) {
                    const auto slot=free[j];
                    live[slot]=true;
                    if (trace_refill) admissions[slot]={.index=next_admission_++};
                    state[slot]={0,0,0,0,0,limit,m_.eos,pre};
                    refresh(slot,pre);
                }
                if (trace_refill) {
                    auto& trace=admissions[free.front()];
                    trace.refill_us=static_cast<uint64_t>(refill_us);
                    for (uint32_t slot=0;slot<batch;++slot)
                        if (live[slot]) trace.simultaneous_cross_bytes+=cross_bytes(cross[slot].frames);
                }
                const auto mark=arena.mark();
                const auto scratch=work_for(uint32_t(admitted)*pre,uint32_t(admitted));
                Commands cmd(device_,pipes_,"prefill");
                step(cmd,scratch,uint32_t(admitted),true);
                const auto submitted=std::chrono::steady_clock::now();
                gpu_ms+=cmd.finish(AnePacing::Stage::decode);
                if (observe_gpu) observe_gpu(submitted,std::chrono::steady_clock::now());
                sample_residency();
                if (!prefill_logits.empty()) {
                    const auto slot=free.front();
                    const bool bad=(admitted!=1 || prefill_logits.size()!=m_.vocab || state[slot].stopped==3);
                    if (!bad) std::memcpy(prefill_logits.data(),scratch.head.contents(),prefill_logits.size_bytes());
                    release_pages(slot);
                    arena.rewind(mark);
                    if (bad) throw std::runtime_error("invalid forced-prefix logit capture");
                    return;
                }
                if (!first_gen_logits.empty()) {
                    const auto slot=free.front();
                    if (admitted!=1 || first_gen_logits.size()!=m_.vocab || state[slot].stopped || limit<2) {
                        release_pages(slot);
                        arena.rewind(mark);
                        throw std::runtime_error("invalid generation-step logit capture setup");
                    }
                }
                arena.rewind(mark);
            }

            active.clear();
            for (uint32_t slot=0;slot<batch;++slot) {
                if (!live[slot]) continue;
                if (!state[slot].stopped) { active.push_back(slot);continue; }
                publish_slot(slot);
            }
            if (active.empty()) {
                if (!admitted) break;
                continue;
            }
            std::memcpy(selection.contents(),active.data(),active.size()*sizeof(uint32_t));
            uint32_t left=0,before=0;
            for (const auto slot:active) {left=std::max(left,limit-state[slot].emitted);before+=state[slot].decisions;}
            const uint32_t wave=std::min(left,k_step);
            if (bounded) {
                size_t wasted=0;
                for (const auto slot:active) {
                    const auto end=std::min(state[slot].position+wave,context);
                    refresh(slot,end);
                    wasted+=(pages[slot].size()*16-state[slot].position)*(page_bytes/16);
                }
                arena.page_waste(wasted);
            }
            const auto mark=arena.mark();
            const auto scratch=work_for(uint32_t(active.size()),uint32_t(active.size()));
            // Keep admission and EOS checks at the normal wave boundary.
            // Give power feedback a chance to pace a long dense wave.
            const double wave_start=gpu_ms;
            for (uint32_t first=0;first<wave;) {
                auto* pace=pipes_.pacing();
                const uint32_t stride=!first_gen_logits.empty() ? 1u : (pace ? pace->decode_slice(wave-first,active.size()) : wave);
                Commands cmd(device_,pipes_,active.size()==batch && wave==k_step ? "generation_full" : "generation_partial");
                for (uint32_t j=0;j<stride;++j) step(cmd,scratch,uint32_t(active.size()),false);
                first+=stride;
                const auto submitted=std::chrono::steady_clock::now();
                gpu_ms+=cmd.finish(AnePacing::Stage::decode);
                if (observe_gpu) observe_gpu(submitted,std::chrono::steady_clock::now());
                if (!first_gen_logits.empty()) {
                    const auto slot=active.front();
                    const bool bad=(active.size()!=1 || state[slot].stopped==3);
                    if (!bad) std::memcpy(first_gen_logits.data(),scratch.head.contents(),first_gen_logits.size_bytes());
                    release_pages(slot);
                    arena.rewind(mark);
                    if (bad) throw std::runtime_error("invalid generation-step logit capture");
                    return;
                }
            }
            sample_residency();
            arena.rewind(mark);
            if (Counters::current || pipes_.adaptive()) {
                uint32_t after=0;
                for (const auto slot:active) after+=state[slot].decisions;
                if (auto* counts=Counters::current)
                    counts->wave(uint32_t(active.size()),wave,after-before,uint32_t(active.size()));
                if (pipes_.adaptive()) pipes_.pacing()->wave(after-before,wave,gpu_ms-wave_start);
            }
            // Complete at this wave boundary before asking the provider to refill.
            for (const auto slot:active) {
                if (!state[slot].stopped) {
                    if (!cross[slot].retryable) continue;
                    const auto* ids=static_cast<const uint32_t*>(output.contents())+size_t(slot)*limit;
                    if (!looping({ids,state[slot].emitted})) continue;
                }
                publish_slot(slot);
            }
        }
    }
}
}
