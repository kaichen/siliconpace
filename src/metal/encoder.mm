#include "app_paths.hpp"
#include "encoder.hpp"
#include <optional>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace flash {
Encoder::Encoder(const Device& d,const Pipelines& p,const Cohere& m,const Weights& w,bool throughput)
    : device_(d),pipes_(p),m_(m),w_(w),folded_(d.shared(m.folded.size()*sizeof(float))),throughput_(throughput) {
    std::memcpy(folded_.contents(),m.folded.data(),folded_.bytes);
    const uint32_t rows=time_rows(m.clip*m.rate/m.hop);
    sincos_=d.shared(size_t(rows)*m.head*sizeof(float));
    auto* trig=static_cast<float*>(sincos_.contents());
    for (uint32_t i=0;i<m.head/2;++i) {
        const float frequency=std::pow(m.enc_theta,-2.0f*float(i)/float(m.head));
        for (uint32_t row=0;row<rows;++row) {
            const float angle=float(row)*frequency;
            trig[row*m.head+2*i]=std::cos(angle);
            trig[row*m.head+2*i+1]=std::sin(angle);
        }
    }
}
void Encoder::subsample(Commands& cmd,Arena& arena,Buffer mel,Buffer output,uint32_t frames) const {
    const size_t strip32_bytes=2*65*32*m_.channels*sizeof(float);
    const uint32_t strip=throughput_ ? 64u : arena.unified() && arena.available()>=strip32_bytes ? 32u : 16u;
    const auto mark=arena.mark();
    const uint32_t c=m_.channels, t1=(frames+1)/2, t2=(t1+1)/2, t3=(t2+1)/2;
    auto down1=arena.floats(size_t(2*strip+1)*32*c);
    auto point1=arena.floats(size_t(2*strip+1)*32*c);
    const size_t narrow_bytes=size_t(strip)*16*c*sizeof(float);
    const auto down2=down1.sub(0,narrow_bytes);
    const auto flat=point1.sub(0,narrow_bytes);
    for (uint32_t at=0;at<t3;at+=strip) {
        const uint32_t rows=std::min(strip,t3-at);
        const uint32_t b2=at ? 2*at-1 : 0, e2=std::min(t2,2*(at+rows-1)+2);
        const uint32_t n2=e2-b2;
        Dispatch p{};
        p.channels=c;p.input_time=frames;p.origin=b2;p.extent=t1;p.rows=n2;
        cmd.groups("sub_s2_strip",{mel,w_.bind(m_.sub_w[0]),w_.bind(m_.sub_b[0]),w_.bind(m_.sub_w[1]),
                   w_.bind(m_.sub_b[1]),down1},MTLSizeMake(c/16,8,(n2+3)/4),128,&p,sizeof(p));
        dense(cmd,down1,w_.bind(m_.sub_w[2]),w_.bind(m_.sub_b[2]),w_.null(),point1,n2*32,c,c,WeightType::f32,5);
        p.input_time=t2;p.input_freq=32;p.output_freq=16;p.origin=at;p.extent=b2;
        cmd.threads("sub_dw3_s2",{point1,w_.bind(m_.sub_w[3]),w_.bind(m_.sub_b[3]),down2},size_t(rows)*16*c,&p);
        dense(cmd,down2,w_.bind(m_.sub_w[4]),w_.bind(m_.sub_b[4]),w_.null(),flat,rows*16,c,c,WeightType::f32,5,1,false,16);
        const size_t bytes=size_t(rows)*m_.d*sizeof(float);
        linear(cmd,w_,flat,m_.pre_out,output.sub(size_t(at)*m_.d*sizeof(float),bytes),rows,m_.pre_bias);
    }
    arena.rewind(mark);
}
double Encoder::run(Arena& arena,Buffer mel,Buffer x,uint32_t frames,size_t mel_mark) const {
    const Input input{mel,frames};
    return run_batch(arena,{&input,1},x,mel_mark);
}
double Encoder::subsample_one(Arena& arena,Input input,Buffer output) const {
    Commands cmd(device_,pipes_);
    subsample(cmd,arena,input.mel,output,input.frames);
    return cmd.finish();
}
double Encoder::run_batch(Arena& arena,std::span<const Input> inputs,Buffer x,size_t mel_mark,
                          std::string_view diagnostic) const {
    std::optional<Commands> buffer(std::in_place,device_,pipes_,diagnostic);
    double gpu_ms=0;
    const uint32_t d=m_.d,f=m_.f;
    uint32_t t=0;
    std::vector<Seq> ranges;
    for (const auto& input:inputs) {
        const uint32_t n=time_rows(input.frames);
        ranges.push_back({t,n});
        subsample(*buffer,arena,input.mel,x.sub(size_t(t)*d*4,size_t(n)*d*4),input.frames);
        t+=n;
    }
    arena.rewind(mel_mark);
    std::vector<TileRef> row_refs,attn_refs,conv_refs;
    const bool packed_route=full_packed_attention(pipes_.full_production());
    // Larger K-quant Nano packs showed token drift with half-packed attention.
    const bool nano_packed=pipes_.nano_throughput() && (pipes_.nano_mma() || inputs.size()<=4);
    const bool packed_attention=throughput_ && ((m_.head==160 && packed_route) || nano_packed);
    const bool mma_attention=packed_attention || (m_.head==160 && !packed_route && full_mma_attention(false));
    const uint32_t attention_tile=mma_attention ? 16 : 8;
    for (uint32_t seq=0;seq<ranges.size();++seq) for(uint32_t row=0;row<ranges[seq].length;++row) {
        row_refs.push_back({seq,row});
        if (row%attention_tile==0) attn_refs.push_back({seq,row});
        if (row%16==0) conv_refs.push_back({seq,row});
    }
    const auto descriptors=device_.shared(ranges.size()*sizeof(Seq)+(row_refs.size()+attn_refs.size()+conv_refs.size())*sizeof(TileRef));
    size_t descriptor_end=0;
    auto upload=[&](const auto& refs) {
        const auto result=descriptors.sub(descriptor_end,refs.size()*sizeof(refs.front()));
        descriptor_end+=result.bytes;
        std::memcpy(result.contents(),refs.data(),result.bytes);
        return result;
    };
    const auto seqs=upload(ranges);
    const auto rows_table=upload(row_refs),attn_table=upload(attn_refs),conv_table=upload(conv_refs);
    const size_t width=size_t(t)*d;
    const auto h=arena.floats(width);
    const auto mark=arena.mark();
    const size_t folded_stride=size_t(d)*(m_.conv_kernel+1)*sizeof(float);
    // Keep GPU bursts short enough to adjust to ANE feedback. Split large
    // layers at the two feed-forward boundaries, preserving operation order.
    const auto submit=[&] {
        gpu_ms+=buffer->finish(AnePacing::Stage::encode);
        buffer.emplace(device_,pipes_,diagnostic);
    };
    const auto paced=[&] {return pipes_.adaptive() || (pipes_.pacing() && pipes_.pacing()->yielding());};
    const bool split=paced() && inputs.size()>=4;
    for (size_t block=0;block<m_.encoder.size();++block) {
        if (block && paced()) submit();
        const auto& l=m_.encoder[block];
        auto ff=[&](const FeedForward& layer) {
            static const bool fp32=[] {
                const auto* value=app_env("FP32_ENCODER_FFN");
                return value && std::string_view(value)=="1";
            }();
            const bool half=!fp32 && d%32==0 && f%32==0 && layer.gate.tensor->type==layer.up.tensor->type;
            const auto count=size_t(t)*f;
            const auto gate=arena.floats(count);
            const auto up=half ? Buffer{} : arena.floats(count);
            const auto packed=half ? arena.take(count*sizeof(uint16_t)) : Buffer{};
            const auto scale=half ? arena.floats(t) : Buffer{};
            const auto maxima=half ? arena.floats(size_t(t)*((f+31)/32)) : Buffer{};
            feed_forward(*buffer,w_,layer,x,h,gate,up,t,d,m_.enc_eps,m_.ff_scale,false,packed,scale,maxima);
            arena.rewind(mark);
        };
        ff(l.ff1);
        if (split) submit();
        auto& cmd=*buffer;
        rms(cmd,x,w_.bind(l.attn_norm),h,t,d,m_.enc_eps);
        auto q=arena.floats(width), k=arena.floats(width), v=arena.floats(width);
        linear(cmd,w_,h,l.q,q,t);linear(cmd,w_,h,l.k,k,t);linear(cmd,w_,h,l.v,v,t);
        Dispatch p{};
        p.rows=t;p.heads=m_.h;p.head_dim=m_.head;p.epsilon=m_.enc_eps;p.scale=1.0f/std::sqrt(float(m_.head));
        cmd.groups("enc_qk_rms_rope",{q,k,w_.bind(l.q_norm),w_.bind(l.k_norm),sincos_,seqs,rows_table},
                   MTLSizeMake((2*t*m_.h+3)/4,1,1),128,&p,sizeof(p));
        if (m_.head!=160 && m_.head!=96) throw std::runtime_error("unsupported packed encoder attention head width");
        if (packed_attention) {
            const auto work=arena.mark();
            const auto tiles=attn_refs.size()*m_.h*3;
            const auto operands=arena.take(tiles*16*m_.head*sizeof(uint16_t));
            const auto scales=arena.floats(tiles);
            cmd.groups(m_.head==96 ? "enc_attn_pack_96" : "enc_attn_pack_160",{q,k,v,operands,scales,seqs,attn_table},
                       MTLSizeMake(attn_refs.size(),m_.h,3),128,&p,sizeof(p));
            cmd.groups(m_.head==96 ? "enc_attn_mma_packed_96" :
                       direct_attention_enabled(pipes_.dynamic_caching()) ? "enc_attn_mma_direct_160" : "enc_attn_mma_packed_160",
                       {operands,scales,h,seqs,attn_table},
                       MTLSizeMake(attn_refs.size(),m_.h,1),128,&p,sizeof(p));
            arena.rewind(work);
        } else cmd.groups(mma_attention ? "enc_attn_mma_160" : m_.head==160 ? "enc_attn_160" : "enc_attn_96",
                          {q,k,v,h,seqs,attn_table},MTLSizeMake(attn_refs.size(),m_.h,1),mma_attention?128:256,&p,sizeof(p));
        linear(cmd,w_,h,l.out,x,t,l.attn_bias,x);
        arena.rewind(mark);
        rms(cmd,x,w_.bind(l.conv_norm),h,t,d,m_.enc_eps);
        auto gates=arena.floats(2*width);
        linear(cmd,w_,h,l.pw1,gates,t,l.pw1_bias);
        const size_t fb=size_t(d)*m_.conv_kernel*sizeof(float);
        auto fw=folded_.sub(block*folded_stride,fb);
        auto bias=folded_.sub(block*folded_stride+fb,size_t(d)*sizeof(float));
        p.in_width=d;p.kernel_width=m_.conv_kernel;
        cmd.groups("enc_conv9",{gates,fw,bias,h,seqs,conv_table},
                   MTLSizeMake((d+31)/32,conv_refs.size(),1),128,&p,sizeof(p));
        linear(cmd,w_,h,l.pw2,x,t,l.pw2_bias,x);
        arena.rewind(mark);
        if (split && inputs.size()>=8) submit();
        ff(l.ff2);
    }
    rms(*buffer,x,w_.bind(m_.out_norm),x,t,d,m_.enc_eps);
    return gpu_ms+buffer->finish(AnePacing::Stage::encode);
}
double Encoder::run_bounded(Arena& arena,std::span<const Seq> sequences,Buffer x,std::string_view diagnostic,
                            size_t layers_per_command) const {
    constexpr uint32_t AttentionPanel=192,ConvPanel=192,Tile=8;
    const uint32_t d=m_.d,f=m_.f,rows_total=sequences.back().offset+sequences.back().length;
    const auto entry=arena.mark();
    arena.category(ArenaUse::encoder);
    const auto seqs=arena.take(sequences.size_bytes());
    std::memcpy(seqs.contents(),sequences.data(),seqs.bytes);
    std::vector<size_t> tile_base;
    size_t tiles=0;
    for (auto seq:sequences) {tile_base.push_back(tiles);tiles+=(seq.length+Tile-1)/Tile;}
    const auto tiles_table=arena.take(tiles*sizeof(TileRef));
    const auto positions=arena.take(size_t(rows_total)*sizeof(uint32_t));
    auto* local_positions=static_cast<uint32_t*>(positions.contents());
    for (auto seq:sequences) for (uint32_t row=0;row<seq.length;++row) local_positions[seq.offset+row]=row;
    auto* ref=static_cast<TileRef*>(tiles_table.contents());
    for (uint32_t i=0;i<sequences.size();++i) for (uint32_t t=0;t<sequences[i].length;t+=Tile)
        *ref++={i,t};
    const auto mark=arena.mark();
    auto slice=[](Buffer b,uint32_t offset,uint32_t rows,uint32_t width,size_t item=4) {
        return b.sub(size_t(offset)*width*item,size_t(rows)*width*item);
    };
    auto panels=[&](uint32_t panel,const auto& execute) {
        for (uint32_t i=0;i<sequences.size();++i) {
            const auto sequence=sequences[i];
            for (uint32_t local=0;local<sequence.length;local+=panel)
                execute(i,sequence,local,std::min(panel,sequence.length-local));
        }
    };
    const size_t folded_weights=size_t(d)*m_.conv_kernel*4,folded_bias=size_t(d)*4;
    const auto run_layer=[&](Commands& cmd,size_t index) {
        const auto& l=m_.encoder[index];
        auto ff=[&](const FeedForward& layer) {
            const bool half=layer.gate.tensor->type==layer.up.tensor->type;
            const size_t per_row=d*4+f*(half?6:8)+(half ? ((f+31)/32+1)*4 : 0);
            const size_t bytes=arena.available();
            if (bytes<per_row+5*255) throw std::runtime_error("Nano FFN panel exceeds arena credits");
            const uint32_t fit=uint32_t((bytes-5*255)/per_row);
            const uint32_t ff_panel=std::min({rows_total,512u,fit>=32 ? fit/32*32 : fit});
            const auto h=arena.floats(ff_panel*d),gate=arena.floats(ff_panel*f);
            const auto packed=half ? arena.take(ff_panel*f*2) : Buffer{};
            const auto maxima=half ? arena.floats(ff_panel*((f+31)/32)) : Buffer{};
            const auto scale=half ? arena.floats(ff_panel) : Buffer{};
            const auto up=half ? Buffer{} : arena.floats(ff_panel*f);
            for (uint32_t offset=0;offset<rows_total;offset+=ff_panel) {
                const uint32_t count=std::min(ff_panel,rows_total-offset);
                feed_forward(cmd,w_,layer,slice(x,offset,count,d),h,gate,up,count,d,
                             m_.enc_eps,m_.ff_scale,false,packed,scale,maxima);
            }
            arena.rewind(mark);
        };
        ff(l.ff1);
        const auto k=arena.take(size_t(rows_total)*d*2),v=arena.take(size_t(rows_total)*d*2);
        const auto h=arena.floats(AttentionPanel*d),projection=arena.floats(AttentionPanel*d);
        Dispatch p{};
        p.heads=m_.h;p.head_dim=m_.head;p.epsilon=m_.enc_eps;p.scale=1.0f/std::sqrt(float(m_.head));
        for (uint32_t start=0;start<rows_total;start+=AttentionPanel) {
            const uint32_t count=std::min(AttentionPanel,rows_total-start);
            rms(cmd,slice(x,start,count,d),w_.bind(l.attn_norm),h,count,d,m_.enc_eps);
            linear(cmd,w_,h,l.k,projection,count);
            p.flags=1;p.origin=start;
            cmd.groups("enc_rope_panel",{projection,w_.bind(l.k_norm),sincos_,slice(k,start,count,d,2),positions},
                       MTLSizeMake(count*m_.h,1,1),32,&p,sizeof(p));
            linear(cmd,w_,h,l.v,projection,count);
            cmd.threads("enc_store_half",{projection,slice(v,start,count,d,2)},size_t(count)*d);
        }
        panels(AttentionPanel,[&](uint32_t i,Seq seq,uint32_t local,uint32_t count) {
            const auto start=seq.offset+local;
            const auto x_part=slice(x,start,count,d);
            rms(cmd,x_part,w_.bind(l.attn_norm),h,count,d,m_.enc_eps);
            linear(cmd,w_,h,l.q,projection,count);
            p.flags=0;p.origin=local;
            cmd.groups("enc_rope_panel",{projection,w_.bind(l.q_norm),sincos_,w_.null(),positions},MTLSizeMake(count*m_.h,1,1),32,&p,sizeof(p));
            p.origin=start;p.extent=count;
            const uint32_t panel_tiles=(count+Tile-1)/Tile;
            const auto table=tiles_table.sub((tile_base[i]+local/Tile)*sizeof(TileRef),panel_tiles*sizeof(TileRef));
            cmd.groups("enc_attn_96_half",{projection,k,v,h,seqs,table},MTLSizeMake(panel_tiles,m_.h,1),256,&p,sizeof(p));
            linear(cmd,w_,h,l.out,x_part,count,l.attn_bias,x_part);
        });
        arena.rewind(mark);

        const auto next=arena.floats(size_t(rows_total)*d);
        const auto conv=arena.floats((ConvPanel+8)*d),gate=arena.floats((ConvPanel+8)*2*d);
        const auto fw=folded_.sub(index*(folded_weights+folded_bias),folded_weights);
        const auto bias=folded_.sub(index*(folded_weights+folded_bias)+folded_weights,folded_bias);
        const auto halo=m_.conv_kernel/2;
        panels(ConvPanel,[&](uint32_t,Seq seq,uint32_t local,uint32_t count) {
            const uint32_t start=local>halo ? local-halo : 0;
            const uint32_t extended=std::min(seq.length,local+count+halo)-start;
            rms(cmd,slice(x,seq.offset+start,extended,d),w_.bind(l.conv_norm),conv,extended,d,m_.enc_eps);
            linear(cmd,w_,conv,l.pw1,gate,extended,l.pw1_bias);
            Dispatch conv_p{};
            conv_p.rows=count;conv_p.in_width=d;conv_p.kernel_width=m_.conv_kernel;
            conv_p.origin=local-start;conv_p.extent=extended;
            cmd.groups("enc_conv_panel",{gate,fw,bias,conv},MTLSizeMake((d+31)/32,(count+15)/16,1),128,&conv_p,sizeof(conv_p));
            const uint32_t row=seq.offset+local;
            linear(cmd,w_,conv,l.pw2,slice(next,row,count,d),count,l.pw2_bias,slice(x,row,count,d));
        });
        cmd.threads("enc_copy_rows",{next,x},size_t(rows_total)*d);
        arena.rewind(mark);
        ff(l.ff2);
    };
    const auto block_count=m_.encoder.size();
    const auto stride=layers_per_command ? layers_per_command : block_count;
    double gpu=0;
    for (size_t first=0;first<block_count;first+=stride) @autoreleasepool {
        const auto end=std::min(first+stride,block_count);
        Commands cmd(device_,pipes_,diagnostic);
        for (size_t index=first;index<end;++index) run_layer(cmd,index);
        if (end==block_count) rms(cmd,x,w_.bind(m_.out_norm),x,rows_total,d,m_.enc_eps);
        gpu+=cmd.finish(AnePacing::Stage::encode);
    }
    arena.rewind(entry);
    return gpu;
}
}
