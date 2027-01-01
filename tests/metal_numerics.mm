#include "metal/pipelines.hpp"
#include "shaders.hpp"
#include "bench/counters.hpp"
#include "test.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#if FLASH_HAS_GGML_ORACLE
#include "ggml.h"
#endif
using namespace flash;

namespace {
Buffer copy(const Device& d,std::span<const float> data) {
    auto b=d.shared(data.size_bytes());
    std::memcpy(b.contents(),data.data(),data.size_bytes());
    return b;
}
#if FLASH_HAS_GGML_ORACLE
void quant_case(const Device& dev,const Pipelines& pipes,std::span<const std::byte> raw,uint32_t k,uint32_t n,WeightType type=WeightType::q3_k) {
    constexpr uint32_t m=37;
    const auto stride=row_bytes(type,k);
    CHECK(raw.size()==stride*n);
    std::vector<float> unpacked(size_t(k)*n),scalar(unpacked.size()),inputs(size_t(m)*k);
    ggml_get_type_traits(static_cast<ggml_type>(type))->to_float(raw.data(),unpacked.data(),int64_t(unpacked.size()));
    if (type==WeightType::q3_k) {
        for (size_t b=0;b<raw.size()/110;++b)
            dequantize_q3_k(std::span<const std::byte,110>(raw.data()+b*110,110),
                            std::span<float,256>(scalar.data()+b*256,256));
        CHECK(unpacked==scalar);
    }
    auto weights=dev.shared(raw.size()),null=dev.shared(256);
    std::memcpy(weights.contents(),raw.data(),raw.size());
    std::memset(null.contents(),0,null.bytes);
    auto gather=dev.shared(unpacked.size()*4),ids=dev.shared(n*4);
    std::iota(static_cast<uint32_t*>(ids.contents()),static_cast<uint32_t*>(ids.contents())+n,0u);
    Dispatch p{};
    p.in_width=k;p.out_width=n;p.weight_stride=stride;p.type=uint32_t(type);p.flags=1;
    Commands embed(dev,pipes);
    embed.threads("embed_rows",{ids,weights,null,gather},unpacked.size(),&p);
    embed.finish();
    CHECK(std::equal(unpacked.begin(),unpacked.end(),static_cast<const float*>(gather.contents())));
    for (size_t i=0;i<inputs.size();++i) inputs[i]=float(int(i%31)-15)/32;
    auto x=copy(dev,inputs),y=dev.shared(size_t(m)*n*4);
    for (const auto [rows,dec_mma]:std::array{std::pair{1u,false},std::pair{4u,false},std::pair{9u,false},
                                             std::pair{m,false},std::pair{4u,true},std::pair{8u,true},std::pair{16u,true}}) {
        Commands cmd(dev,pipes);
        dense(cmd,x,weights,null,null,y,rows,k,n,type,0,1,rows==4 || dec_mma,0,dec_mma);
        cmd.finish();
        const auto* actual=static_cast<const float*>(y.contents());
        for (uint32_t r=0;r<rows;++r) for (uint32_t c=0;c<n;++c) {
            double expected=0,half_error=0;
            for (uint32_t j=0;j<k;++j) {
                const float weight=unpacked[size_t(c)*k+j],input=inputs[size_t(r)*k+j];
                expected+=double(weight)*input;
                half_error+=std::abs(double(weight)-float(_Float16(weight)))*std::abs(input);
            }
            near(actual[size_t(r)*n+c],float(expected),float(0.0001*(1+std::abs(expected))+(rows==m || dec_mma ? half_error : 0)));
        }
    }
}
void quant_numerics(const Device& dev,const Pipelines& pipes) {
    constexpr uint32_t columns=9;
    std::array<std::byte,columns*110> corners{};
    const _Float16 multiplier=0.0625f;
    for (size_t row=0;row<columns;++row) {
        auto* b=corners.data()+row*110;
        for (size_t j=0;j<32;++j) b[j]=std::byte(uint8_t(0x01u<<((j+row)&7)));
        for (size_t j=0;j<64;++j) b[32+j]=std::byte(uint8_t(0xe4u+(j+row)%4));
        for (size_t g=0;g<16;++g) {
            constexpr uint8_t codes[]{0,1,15,16,31,32,47,48,62,63};
            const auto code=codes[(row+g)%std::size(codes)];
            b[96+(g&7)]|=std::byte((code&15)<<(4*(g>>3)));
            b[104+(g&3)]|=std::byte((code>>4)<<(2*(g>>2)));
        }
        std::memcpy(b+108,&multiplier,sizeof(multiplier));
    }
    quant_case(dev,pipes,corners,256,columns);
    const auto model=root/"models/cohere-transcribe-2-nano-q3_k_s.gguf";
    if (std::filesystem::exists(model)) {
        Gguf file(model);
        const auto& tensor=file.tensor("enc.blk.0.ff1.gate.weight");
        CHECK(tensor.type==WeightType::q3_k);
        quant_case(dev,pipes,{file.mapping()->data()+tensor.offset,row_bytes(tensor.type,tensor.shape[0])*columns},
                uint32_t(tensor.shape[0]),columns);
    }
    for (auto type:{WeightType::q4_k,WeightType::q5_k,WeightType::q6_k}) {
        const auto stride=row_bytes(type,256);
        std::vector<std::byte> raw(columns*stride);
        for (size_t i=0;i<raw.size();++i) raw[i]=std::byte((i*79+i/5)%256);
        for (size_t i=0;i<raw.size();i+=stride) {
            const _Float16 scale=0.0009765625f,minimum=0.00048828125f;
            if (type==WeightType::q6_k) std::memcpy(raw.data()+i+208,&scale,2);
            else {
                std::memcpy(raw.data()+i,&scale,2);
                std::memcpy(raw.data()+i+2,&minimum,2);
            }
        }
        quant_case(dev,pipes,raw,256,columns,type);
    }
}
void cache_quantization(const Device& dev,const Pipelines& pipes) {
    constexpr uint32_t width=128;
    std::array<float,width> input{},gamma{};
    float squares=0;
    for (uint32_t i=0;i<width;++i) {
        input[i]=float(int(i%29)-13)*0.0625f;
        gamma[i]=0.625f+float(i)*0.0031f;
        squares+=input[i]*input[i];
    }
    const auto x=copy(dev,input),norm=copy(dev,gamma);
    Dispatch p{};
    p.head_dim=width;p.epsilon=2.44140625e-10f;
    const auto scale=1/std::sqrt(squares/width+p.epsilon);
    std::array<float,width> expected_key{};
    for (uint32_t i=0;i<width;++i) expected_key[i]=(input[i]*scale)*gamma[i];
    for (const auto& [kind,kernel]:std::array{
        std::pair{WeightType::q8_0,"cross_pack_kv_q8"},std::pair{WeightType::q4_0,"cross_pack_kv_q4"}}) {
        const auto bytes=row_bytes(kind,width);
        auto k=dev.shared(bytes),v=dev.shared(bytes);
        Commands cmd(dev,pipes);
        cmd.groups(kernel,{x,x,norm,k,v},MTLSizeMake(1,1,1),32,&p,sizeof(p));
        cmd.finish();
        std::array<float,width> decoded{},oracle{};
        std::array<std::byte,width*2> reference{};
        const auto type=ggml_type(kind);
        const auto* traits=ggml_get_type_traits(type);
        CHECK(ggml_quantize_chunk(type,input.data(),reference.data(),0,1,width,nullptr)==bytes);
        CHECK(std::memcmp(reference.data(),v.contents(),bytes)==0);
        CHECK(ggml_quantize_chunk(type,expected_key.data(),reference.data(),0,1,width,nullptr)==bytes);
        traits->to_float(reference.data(),oracle.data(),width);
        traits->to_float(k.contents(),decoded.data(),width);
        for (uint32_t i=0;i<width;++i) near(decoded[i],oracle[i],1e-5f);
    }
}
#endif
// Compare all five generation projections bit-for-bit against separate FP32 RMS
// and dot kernels. The last selected slot is live, even in a partially ended wave.
void low_projections(const Device& d,const Pipelines& pipes,WeightType type) {
    constexpr uint32_t width=1024,cols=35;
    const auto stride=row_bytes(type,width);
    auto w=d.shared(cols*stride);
    auto* data=static_cast<uint8_t*>(w.contents());
    const uint32_t block=row_bytes(type,type==WeightType::q3_k || type==WeightType::q4_k ? 256 : 32);
    for (uint32_t i=0;i<cols*stride;i+=block) {
        const _Float16 scale=_Float16((1+i%13)*.0001f);
        for (uint32_t j=0;j<block;++j) data[i+j]=uint8_t(i*23+j*17);
        std::memcpy(data+i+(type==WeightType::q3_k ? 108 : 0),&scale,2);
        if (type==WeightType::q4_k) std::memcpy(data+i+2,&scale,2);
    }
    // Distinct gate/up columns expose swapped halves in the paired Q4 path.
    auto up=d.shared(w.bytes);
    for (uint32_t c=0;c<cols;++c)
        std::memcpy(static_cast<uint8_t*>(up.contents())+c*stride,data+(cols-1-c)*stride,stride);
    std::vector<float> input(width*4),g(width);
    for (size_t i=0;i<input.size();++i) input[i]=float(int(i%41)-20)/31;
    for (size_t i=0;i<g.size();++i) g[i]=float(i%29+1)/28;
    auto x=copy(d,input),gamma=copy(d,g);
    auto states=d.shared(5*sizeof(DecodeState)),selection=d.shared(4*sizeof(uint32_t));
    auto* state=static_cast<DecodeState*>(states.contents());
    auto* slots=static_cast<uint32_t*>(selection.contents());
    for (uint32_t i=0;i<4;++i) slots[i]=4-i;
    auto h=d.shared(width*4*4);
    const size_t bytes=(4*cols+1)*4;
    std::array<Buffer,7> ref,got;
    for (auto* set:{&ref,&got}) for (auto& b:*set) b=d.shared(bytes);
    for (uint32_t rows=1;rows<=4;++rows) {
        Dispatch p{};
        p.in_width=width;p.rows=rows;p.weight_stride=row_bytes(type,width);p.epsilon=1e-5f;
        p.scale=.5f;p.keys=(cols+31)/32;p.origin=cols;p.extent=cols-2;
        for (uint32_t i=0;i<5;++i) state[i].stopped=1;
        state[slots[rows-1]].stopped=0;
        for (auto* set:{&ref,&got}) for (auto b:*set) std::memset(b.contents(),0xa5,bytes);
        auto run=[&](bool fused) {
            Commands cmd(d,pipes);
            auto& y=fused ? got : ref;
            auto dispatch=[&](const char* name,std::initializer_list<Buffer> args,uint32_t threads=128) {
                const bool head=threads==256;
                const bool dense=std::string_view(name)=="low_dense_";
                const bool paired=fused && type==WeightType::q4_0 && std::string_view(name)!="low_gate_" && !head;
                const uint32_t tile=head ? 32 : dense && paired ? 8 : fused && !dense ? 16 : 4;
                cmd.groups(projection_name(name,type),args,MTLSizeMake((p.out_width+tile-1)/tile,1,1),
                           head ? 256 : tile*(paired ? 16 : 32),&p,sizeof(p),fused && !dense ? rows*width*sizeof(float) : 0);
            };
            p.flags=0;p.out_width=p.origin+2*p.extent;
            if (fused) dispatch("low_qkv_",{x,gamma,w,w,w,y[0],y[1],y[2],states,selection});
            else {
                rms(cmd,x,gamma,h,rows,width,p.epsilon);
                dispatch("decode_qkv_",{h,w,w,w,y[0],y[1],y[2]});
            }
            p.out_width=cols;
            if (fused) dispatch("low_cross_",{x,gamma,w,y[3],states,selection});
            else dispatch("decode_small_m_",{h,w,x,x,y[3]});
            p.flags=3;
            if (fused) {
                dispatch("low_gate_",{x,gamma,w,up,x,gamma,y[4],states,selection});
                dispatch("low_dense_",{x,w,gamma,x,y[5],states,selection});
                dispatch("low_head_",{type==WeightType::q8_0 ? h : x,gamma,w,y[6],states,selection},256);
            } else {
                dispatch("decode_gate_up_",{h,w,up,x,gamma,y[4]});
                dispatch("decode_small_m_",{x,w,gamma,x,y[5]});
                dispatch("head_tile_max_",{h,w,y[6]},256);
            }
            cmd.finish();
        };
        run(false);run(true);
        for (size_t i=0;i<got.size();++i) CHECK(!std::memcmp(ref[i].contents(),got[i].contents(),bytes));
        state[slots[rows-1]].stopped=2;
        for (auto b:got) std::memset(b.contents(),0xa5,bytes);
        run(true);
        for (auto b:got) {
            const auto* data=static_cast<const uint8_t*>(b.contents());
            CHECK(std::all_of(data,data+bytes,[](uint8_t v){return v==0xa5;}));
        }
    }
}
void gemms(const Device& d,const Pipelines& p) {
    for (auto type:{WeightType::q8_0,WeightType::q4_0,WeightType::q3_k,WeightType::q4_k})
        low_projections(d,p,type);
    constexpr uint32_t rows=33, k=256, out=9;
    std::vector<float> x(rows*k), reference(out*k);
    for (size_t i=0;i<x.size();++i) x[i]=float(int(i%19)-9)/32;
    auto input=copy(d,x),sentinel=d.shared(256),dest=d.shared(rows*out*sizeof(float));
    for (auto type:{WeightType::f32,WeightType::f16,WeightType::q8_0,WeightType::q4_0,WeightType::q4_k}) {
        const auto stride=row_bytes(type,k);
        auto w=d.shared(stride*out);
        auto* base=static_cast<uint8_t*>(w.contents());
        std::memset(base,0,w.bytes);
        for (uint32_t r=0;r<out;++r) {
            auto* row=base+r*stride;
            if (type==WeightType::q4_k) {
                constexpr uint16_t s=0x3400, m=0x3000; // 0.25 and 0.125
                std::memcpy(row,&s,2);std::memcpy(row+2,&m,2);
                std::fill(row+4,row+8,0x43); // scales 3, then high scale bits = 1
                std::fill(row+8,row+12,0x82); // minima 2, then high min bits = 2
                std::fill(row+12,row+16,0x54); // scales 20 / minima 37 for groups 4..7
                for (uint32_t j=0;j<128;++j) row[16+j]=uint8_t((j+r)%16 | ((j+2*r+3)%16)<<4);
            }
            for (uint32_t j=0;j<k;++j) {
                float value=0;
                const int q=int((j+2*r)%16)-8;
                switch(type) {
                    case WeightType::f32: value=q*0.25f;std::memcpy(row+4*j,&value,4);break;
                    case WeightType::f16: {
                        const _Float16 half=q*0.25f;
                        value=float(half);std::memcpy(row+2*j,&half,2);break;
                    }
                    case WeightType::q8_0: {
                        const uint16_t s=0x3400; auto* b=row+(j/32)*34;
                        std::memcpy(b,&s,2); b[2+j%32]=uint8_t(int8_t(q));value=q*0.25f;break;
                    }
                    case WeightType::q4_0: {
                        const uint16_t s=0x3400; auto* b=row+(j/32)*18;
                        std::memcpy(b,&s,2);b[2+j%16]|=uint8_t((q+8)<<((j%32)/16*4));value=q*0.25f;break;
                    }
                    case WeightType::q4_k: {
                        const auto g=j/32, at=(g/2)*32+j%32;
                        const auto nibble=g%2 ? (at+2*r+3)%16 : (at+r)%16;
                        value=0.25f*(g<4 ? 3 : 20)*nibble-0.125f*(g<4 ? 2 : 37);
                        break;
                    }
                    case WeightType::q5_k:
                    case WeightType::q6_k:
                    case WeightType::q3_k: throw std::logic_error("covered by GGML oracle fixtures");
                }
                reference[r*k+j]=value;
            }
        }
        for (auto n:{1u,4u,9u,rows}) {
            // The 33rd row crosses both the 32-row Q8 projection tile and
            // the 16-row token head. Nine columns exercise both tail masks.
            const bool wide=n==rows;
            if (wide && type!=WeightType::q8_0) continue;
            Commands cmd(d,p);
            dense(cmd,input,w,sentinel,sentinel,dest,n,k,out,type,wide ? 8u : 0u,1,n==4);
            Buffer votes{};
            if (wide) {
                votes=d.shared(n*sizeof(HeadItem));
                Dispatch head{};
                head.rows=n;head.in_width=k;head.out_width=out;head.weight_stride=stride;head.keys=1;
                cmd.groups("head_tile_mma_q8_0",{input,w,votes},MTLSizeMake(1,(n+15)/16,1),64,&head,sizeof(head));
            }
            cmd.finish();
            for (uint32_t r=0;r<n;++r) for (uint32_t c=0;c<out;++c) {
                float expected=0;
                for (uint32_t i=0;i<k;++i) expected+=x[r*k+i]*reference[c*k+i];
                near(static_cast<const float*>(dest.contents())[r*out+c],expected,1e-4f);
            }
            if (wide) for (uint32_t r=0;r<n;++r) {
                const auto* scores=static_cast<const float*>(dest.contents())+r*out;
                const auto best=std::max_element(scores,scores+out);
                const auto vote=static_cast<const HeadItem*>(votes.contents())[r];
                CHECK(!vote.invalid && vote.id==uint32_t(best-scores) && vote.score==*best);
            }
        }
    }
}
void projection_orientation(const Device& d,const Pipelines& pipes) {
    constexpr uint32_t rows=65,k=64,columns=67;
    std::vector<float> weights(size_t(columns)*k),input(size_t(rows)*k),residual(size_t(rows)*columns);
    std::array<float,columns> bias{};
    for (uint32_t c=0;c<columns;++c) {
        bias[c]=float(c%8)/8;
        weights[c*k+(c*11+5)%k]=c%3 ? 0.5f : -2.f;
    }
    for (uint32_t i=0;i<input.size();++i) input[i]=float(int(i%203)-101)/16;
    for (uint32_t i=0;i<residual.size();++i) residual[i]=float(i%11)/8;
    auto x=copy(d,input),w=copy(d,weights),b=copy(d,bias),r=copy(d,residual),y=d.shared(residual.size()*4);
    Dispatch p{};
    p.rows=rows;p.in_width=k;p.out_width=columns;p.weight_stride=k*4;p.scale=.5f;
    for (const auto [name,tile]:std::array{std::pair{"enc_m1_s32_f32",32u},std::pair{"enc_m1_s40_f32",32u},
            std::pair{"enc_m1_db_f32",32u},std::pair{"enc_m1_r64_f32",64u}}) {
        for (const uint32_t flags:{0u,3u}) {
            p.flags=flags;
            Commands cmd(d,pipes);
            cmd.groups(name,{x,w,b,r,y,b},MTLSizeMake(2,(rows+tile-1)/tile,1),tile*4,&p,sizeof(p));
            cmd.finish();
            const auto* out=static_cast<const float*>(y.contents());
            for (uint32_t a=0;a<rows;++a) for (uint32_t c=0;c<columns;++c) {
                const auto index=a*columns+c;
                const auto dot=input[a*k+(c*11+5)%k]*(c%3 ? 0.5f : -2.f);
                near(out[index],flags ? residual[index]+.5f*(dot+bias[c]) : dot,0);
            }
        }
    }
}

void wide_down(const Device& d,const Pipelines& p) {
    {
        constexpr uint32_t rows=64,width=3072,cols=1024;
        const uint32_t stride=row_bytes(WeightType::q8_0,width);
        auto weights=d.shared(stride*cols);
        auto data=static_cast<std::byte*>(weights.contents());
        for (size_t i=0;i<weights.bytes;i+=34) {
            const _Float16 scale=0.001f;
            std::memcpy(data+i,&scale,2);
            for (size_t j=2;j<34;++j) data[i+j]=std::byte((i+j)%255);
        }
        std::vector<float> input(rows*width);
        for (size_t i=0;i<input.size();++i) input[i]=float(int(i%61)-30)/3;
        input[width-1]=131072;input[32*width]=-120000;input.back()=131072;
        auto x=copy(d,input),res=copy(d,std::vector<float>(rows*cols,0.1f));
        auto ref=d.shared(rows*cols*4),out=d.shared(rows*cols*4);
        for (uint32_t m:{2,5,8,9,16,17,21,24,32,33,48,64}) {
            Commands cmd(d,p);
            dense(cmd,x,weights,res,res,ref,m,width,cols,WeightType::q8_0,10,1,true);
            Dispatch args{};
            args.rows=m;args.in_width=width;args.out_width=cols;args.weight_stride=stride;args.flags=10;args.scale=1;
            if (m>32)
                cmd.groups("decode_down64_q8_0",{x,weights,res,res,out},MTLSizeMake(cols/32,1,1),128,&args,sizeof(args));
            else
                cmd.groups(m==2 ? "decode_down2_q8_0" : "decode_down8_q8_0",{x,weights,res,res,out},
                           MTLSizeMake(cols/4,m==2 ? 1 : (m+7)/8,1),128,&args,sizeof(args));
            cmd.finish();
            CHECK(std::memcmp(out.contents(),ref.contents(),size_t(m)*cols*4)==0);
            for (uint32_t row:{0u,m-1}) for (uint32_t col:{0u,31u,32u,cols-1}) {
                double sum=0.1;
                for (uint32_t j=0;j<width;++j) {
                    const auto block=data+col*stride+(j/32)*34;
                    const auto q=static_cast<int8_t>(block[2+j%32]);
                    sum+=double(input[row*width+j])*q*double(_Float16(0.001f));
                }
                near(static_cast<float*>(out.contents())[row*cols+col],float(sum),.05f);
            }
        }
    }
    constexpr uint32_t k=3840,n=1280,m=97;
    std::vector<float> weights(size_t(k)*n,0);
    for (uint32_t j=0;j<n;++j) {weights[j*k]=0.25f;weights[j*k+1]=0.125f;weights[j*k+2]=0.5f;}
    const auto w=copy(d,weights);
    std::vector<float> large(size_t(m)*k,0);
    for (uint32_t r=0;r<m;++r) {
        large[r*k]=r&1 ? -120000.0f : 120000.0f;
        large[r*k+1]=120000.0f;
        large[r*k+2]=44000.0f;
    }
    auto x=copy(d,large),y=d.shared(m*n*4),pad=d.shared(256);
    const auto packed=d.shared(size_t(m)*k*2),scales=d.shared(size_t(m)*4);
    const auto bias=copy(d,std::vector<float>(n,3.5f));
    const auto residual=copy(d,std::vector<float>(size_t(m)*n,12.0f));
    for (uint32_t r:{1,4,9,32,97}) {
        Commands cmd(d,p);
        dense(cmd,x,w,pad,pad,y,r,k,n,WeightType::f32,8,1,r<=4);
        cmd.finish();
        for (uint32_t i=0;i<r;++i) {
            const double value=0.25*large[i*k]+0.125*large[i*k+1]+0.5*large[i*k+2];
            near(static_cast<float*>(y.contents())[i*n+n-1],float(value),0.01f);
        }
        Commands half(d,p);
        pack_swiglu(half,x,packed,scales,r,k);
        dense_scaled_swiglu(half,packed,scales,w,bias,residual,y,r,k,n,WeightType::f32,3,0.5f);
        half.finish();
        for (uint32_t i=0;i<r;++i) {
            near(static_cast<float*>(scales.contents())[i],120000.0f/16384,1e-6f);
            const float expected=12.0f+0.5f*(0.25f*large[i*k]+0.125f*large[i*k+1]+0.5f*large[i*k+2]+3.5f);
            near(static_cast<float*>(y.contents())[i*n+n-1],expected,8.0f);
        }
        Dispatch dims{};
        dims.rows=r;dims.in_width=k;dims.out_width=n;dims.weight_stride=k*4;dims.flags=3;dims.scale=.5f;
        Commands staged(d,p);
        staged.groups("enc_m1_down_f32",{packed,w,bias,residual,y,scales},
                      MTLSizeMake(n/64,(r+31)/32,1),128,&dims,sizeof(dims));
        staged.finish();
        for (uint32_t i=0;i<r;++i) {
            const float expected=12.0f+0.5f*(0.25f*large[i*k]+0.125f*large[i*k+1]+0.5f*large[i*k+2]+3.5f);
            near(static_cast<float*>(y.contents())[i*n+n-1],expected,8.0f);
        }
    }
}

void wide_fused_gate(const Device& d,const Pipelines& pipes) {
    constexpr uint32_t k=1280,n=3840,m=97;
    std::vector<float> input(size_t(k)*m,0);
    for (uint32_t row=0;row<m;++row) input[row*k]=1;
    const auto x=copy(d,input);
    std::vector<float> weight(size_t(k)*n,0);
    for (uint32_t col=0;col<n;++col) weight[col*k]=400;
    const auto wg=copy(d,weight);
    for (uint32_t col=0;col<n;++col) weight[col*k]=300;
    const auto wu=copy(d,weight);
    const auto scratch=d.shared(256),output=d.shared(size_t(m)*n*sizeof(float));
    for (const uint32_t rows:{1,4,9,32,97}) {
        const bool decoder=rows<32;
        const uint32_t tile=decoder ? 4u : (rows<96 ? 32u : 64u);
        const uint32_t width=decoder ? 4u : 32u;
        Dispatch p{};
        p.rows=rows;p.in_width=k;p.out_width=n;p.weight_stride=k*sizeof(float);
        Commands cmd(d,pipes);
        const auto kernel=decoder ? "decode_gate_up_f32" : (tile==32 ? "encoder_gate32_f32" : "encoder_gate64_f32");
        cmd.groups(kernel,{x,wg,wu,scratch,scratch,output},
                   MTLSizeMake((n+width-1)/width,(rows+tile-1)/tile,1),
                   decoder ? 128 : tile*4,&p,sizeof(p));
        cmd.finish();
        const auto* result=static_cast<const float*>(output.contents());
        near(result[0],120000,0.01f);
        near(result[size_t(rows)*n-1],120000,0.01f);
    }
    const auto maxima=d.shared(size_t(m)*(n/32)*4),packed=d.shared(size_t(m)*n*2),scales=d.shared(m*4);
    Dispatch p{};
    p.rows=m;p.in_width=k;p.out_width=n;p.weight_stride=k*sizeof(float);
    for (const auto [name,tile]:std::array{std::pair{"enc_gate2_f32",64u},
            std::pair{"enc_m1_gate32_f32",32u},std::pair{"enc_m1_gate64_f32",64u}}) {
        Commands fused(d,pipes);
        p.in_width=k;
        fused.groups(name,{x,wg,wu,scratch,scratch,output,maxima},MTLSizeMake(n/32,(m+tile-1)/tile,1),tile*4,&p,sizeof(p));
        p.in_width=n;
        fused.groups("enc_pack_down_input",{output,maxima,packed,scales},MTLSizeMake(m,1,1),128,&p,sizeof(p));
        fused.finish();
        near(static_cast<const float*>(maxima.contents())[m*(n/32)-1],120000,0.01f);
        near(static_cast<const float*>(scales.contents())[m-1],120000.0f/16384,1e-6f);
        near(float(static_cast<const _Float16*>(packed.contents())[size_t(m)*n-1]),16384,0.01f);
    }
}

void packed_q8_gate(const Device& d,const Pipelines& pipes) {
    // Full encoder width, two output tiles and three rows in the final gate tile.
    constexpr uint32_t m=67,k=1280,n=64;
    Dispatch p{};
    p.rows=m;p.in_width=k;p.out_width=n;p.weight_stride=row_bytes(WeightType::q8_0,k);
    p.flags=3;p.epsilon=1e-5f;
    std::vector<float> input(m*k),gain(k);
    for (size_t i=0;i<input.size();++i) input[i]=float(int(i%131)-65)/37;
    for (size_t i=0;i<k;++i) gain[i]=0.5f+float(i%29)/31;
    const auto x=copy(d,input),gamma=copy(d,gain),bias=copy(d,std::vector<float>(n,0.125f));
    auto weights=[&](int seed) {
        auto w=d.shared(n*p.weight_stride);
        for (size_t i=0;i<w.bytes/34;++i) {
            auto* block=static_cast<int8_t*>(w.contents())+34*i;
            const _Float16 scale=float(1+i%5)/2048;
            std::memcpy(block,&scale,sizeof(scale));
            for (int j=0;j<32;++j) block[2+j]=int((i*7+j*seed)%127)-63;
        }
        return w;
    };
    const auto gate=weights(11),up=weights(17);
    const auto ref=d.shared(m*n*4),ref_max=d.shared(m*(n/32)*4);
    const auto output=d.shared(ref.bytes),maxima=d.shared(ref_max.bytes);
    std::memset(output.contents(),0xff,output.bytes);
    std::memset(maxima.contents(),0xff,maxima.bytes);
    Commands cmd(d,pipes);
    for (bool packed:{false,true}) {
        const auto h=d.shared(m*k*(packed?2:4));
        cmd.groups(packed?"enc_rms_packed":"rms_rows",{x,gamma,h},MTLSizeMake(m,1,1),32,&p,sizeof(p));
        cmd.groups(packed?"enc_gate_packed_q8_0":"enc_gate2_q8_0",
                   {h,gate,up,bias,bias,packed?output:ref,packed?maxima:ref_max},
                   MTLSizeMake(n/32,(m+63)/64,1),256,&p,sizeof(p));
    }
    cmd.finish();
    CHECK(std::memcmp(ref.contents(),output.contents(),ref.bytes)==0);
    CHECK(std::memcmp(ref_max.contents(),maxima.contents(),ref_max.bytes)==0);
}

void packed_isolation(const Device& d,const Pipelines& pipes) {
    const Seq sequences[]{{0,1},{1,2}};
    const TileRef tiles[]{{0,0},{1,0}};
    const auto seq=d.shared(sizeof(sequences)),tile=d.shared(sizeof(tiles));
    std::memcpy(seq.contents(),sequences,sizeof(sequences));
    std::memcpy(tile.contents(),tiles,sizeof(tiles));
    constexpr uint32_t width=96;
    const auto zero=copy(d,std::vector<float>(3*width));
    std::vector<float> values(3*width);
    for (uint32_t i=0;i<3;++i) std::fill_n(values.begin()+i*width,width,i==0 ? 2.0f : 10.0f+4*(i-1));
    const auto v=copy(d,values),output=d.shared(3*width*4);
    Dispatch p{};
    p.heads=1;p.head_dim=width;p.scale=1.0f/std::sqrt(float(width));
    Commands att(d,pipes);
    att.groups("enc_attn_96",{zero,zero,v,output,seq,tile},MTLSizeMake(2,1,1),256,&p,sizeof(p));
    att.finish();
    for (uint32_t i=0;i<3*width;++i) near(static_cast<const float*>(output.contents())[i],i<width ? 2.0f : 12.0f,1e-6f);

    std::vector<float> gate(3*2*width);
    for (uint32_t i=0;i<3;++i) std::fill_n(gate.begin()+i*2*width,width,float(i+1));
    auto g=copy(d,gate),w=copy(d,std::vector<float>(9*width,1)),b=copy(d,std::vector<float>(width));
    p.in_width=width;p.kernel_width=9;
    Commands conv(d,pipes);
    conv.groups("enc_conv9",{g,w,b,output,seq,tile},MTLSizeMake(width/32,2,1),128,&p,sizeof(p));
    conv.finish();
    for (uint32_t i=0;i<3*width;++i) {
        const float sum=i<width ? 0.5f : 2.5f;
        near(static_cast<const float*>(output.contents())[i],sum/(1+std::exp(-sum)),1e-6f);
    }
}

void argmax_and_rms(const Device& d,const Pipelines& pipes) {
    constexpr float eps=2.44140625e-10f;
    const auto raw=copy(d,std::array{0.f,0.f,0.f,0.f,1e-9f,-1e-9f,1e-9f,-1e-9f});
    const auto gamma=copy(d,std::array{1.f,1.f,1.f,1.f});
    const auto y=d.shared(8*4);
    Commands norm(d,pipes);
    rms(norm,raw,gamma,y,2,4,eps);
    norm.finish();
    const auto* normalized=static_cast<const float*>(y.contents());
    for (uint32_t i=0;i<4;++i) near(normalized[i],0,0);
    near(normalized[4],1e-9f/std::sqrt(eps),1e-9f);

    const auto items=d.shared(6*sizeof(HeadItem)),states=d.shared(2*sizeof(DecodeState));
    const auto selected=d.shared(2*4),ids=d.shared(4*4);
    auto* raw_items=static_cast<HeadItem*>(items.contents());
    const HeadItem entries[]{{2,9,0},{2,3,0},{1,0,0},{2,1,0},{0,0,1},{1,2,0}};
    std::memcpy(raw_items,entries,sizeof(entries));
    auto* s=static_cast<DecodeState*>(states.contents());
    s[0]=s[1]={15,0,0,0,0,2,7,6};
    auto* order=static_cast<uint32_t*>(selected.contents());order[0]=0;order[1]=1;
    Dispatch p{};
    p.keys=3;p.origin=1;p.extent=2;
    Commands head(d,pipes);
    head.groups("head_finish",{items,states,ids,selected},MTLSizeMake(2,1,1),128,&p,sizeof(p));
    head.finish();
    CHECK(s[0].next==3 && s[0].position==16 && s[0].emitted==1 && s[0].stopped==0);
    CHECK(s[1].stopped==3 && s[1].position==15);

    constexpr uint32_t rows=9,width=32,vocab=65,tiles=2;
    std::vector<float> activations(rows*width),weights(vocab*width);
    for (uint32_t row=0;row<rows;++row) activations[row*width]=1;
    activations.back()=std::numeric_limits<float>::infinity();
    weights[5*width]=weights[64*width]=2;
    const auto input=copy(d,activations),model=copy(d,weights);
    const auto votes=d.shared(rows*tiles*sizeof(HeadItem)),new_states=d.shared(rows*sizeof(DecodeState));
    const auto live=d.shared(rows*4),emitted=d.shared(rows*2*4);
    auto* slot_state=static_cast<DecodeState*>(new_states.contents());
    for (uint32_t row=0;row<rows;++row) {
        slot_state[row]={15,0,0,0,0,2,7,6};
        static_cast<uint32_t*>(live.contents())[row]=row;
    }
    p.rows=rows;p.in_width=width;p.out_width=vocab;p.weight_stride=width*sizeof(float);p.keys=tiles;
    Commands fused(d,pipes);
    fused.groups("head_tile_mma8_f32",{input,model,votes},MTLSizeMake(tiles,(rows+7)/8,1),128,&p,sizeof(p));
    fused.groups("head_finish",{votes,new_states,emitted,live},MTLSizeMake(rows,1,1),128,&p,sizeof(p));
    fused.finish();
    for (uint32_t row=0;row+1<rows;++row)
        CHECK(slot_state[row].next==5 && slot_state[row].emitted==1 && slot_state[row].stopped==0);
    CHECK(slot_state[rows-1].stopped==3 && slot_state[rows-1].position==15);
}

template<uint32_t width>
void mma_attention_boundaries(const Device& device,const Pipelines& pipes) {
    CHECK(pipes.get(width==96 ? "enc_attn_mma_packed_96" : "enc_attn_mma_160").staticThreadgroupMemoryLength<=device.gpu.maxThreadgroupMemoryLength);
    auto run=[&](std::span<const uint32_t> lengths,float magnitude) {
        std::vector<Seq> ranges;
        std::vector<TileRef> tiles;
        uint32_t rows=0;
        for (const auto count:lengths) {
            const auto sequence=uint32_t(ranges.size());
            ranges.push_back({rows,count});
            for (uint32_t j=0;j<count;j+=16) tiles.push_back({sequence,j});
            rows+=count;
        }
        std::vector<float> q(rows*width),k(q.size()),v(q.size());
        for (uint32_t i=0;i<q.size();++i) {
            q[i]=std::sin(float(i)*.193f)*magnitude;
            k[i]=std::cos(float(i)*.117f)*magnitude;
            const float offset=i<lengths[0]*width ? -.7f : .8f;
            v[i]=(std::sin(float(i)*.253f)*0.25f+offset)*magnitude;
        }
        auto qgpu=copy(device,q),kgpu=copy(device,k),vgpu=copy(device,v),out=device.shared(q.size()*4);
        auto seq=device.shared(ranges.size()*sizeof(Seq)),tile=device.shared(tiles.size()*sizeof(TileRef));
        std::memcpy(seq.contents(),ranges.data(),seq.bytes);std::memcpy(tile.contents(),tiles.data(),tile.bytes);
        Dispatch p{};p.heads=1;p.head_dim=width;p.scale=1/(std::sqrt(float(width))*magnitude*magnitude);
        if constexpr (width==160) {
            Commands cmd(device,pipes);
            cmd.groups("enc_attn_mma_160",{qgpu,kgpu,vgpu,out,seq,tile},MTLSizeMake(tiles.size(),1,1),128,&p,sizeof(p));
            cmd.finish();
        }
        auto packed=device.shared(tiles.size()*3*16*width*2),scales=device.shared(tiles.size()*3*4);
        auto packed_out=device.shared(out.bytes),direct_out=device.shared(out.bytes);
        Commands packed_cmd(device,pipes);
        packed_cmd.groups(width==96 ? "enc_attn_pack_96" : "enc_attn_pack_160",{qgpu,kgpu,vgpu,packed,scales,seq,tile},
                          MTLSizeMake(tiles.size(),1,3),128,&p,sizeof(p));
        packed_cmd.groups(width==96 ? "enc_attn_mma_packed_96" : "enc_attn_mma_packed_160",{packed,scales,packed_out,seq,tile},
                          MTLSizeMake(tiles.size(),1,1),128,&p,sizeof(p));
        if constexpr (width==160) packed_cmd.groups("enc_attn_mma_direct_160",{packed,scales,direct_out,seq,tile},
                          MTLSizeMake(tiles.size(),1,1),128,&p,sizeof(p));
        packed_cmd.finish();
        const auto* actual=static_cast<const float*>(packed_out.contents());
        if constexpr (width==160) {
            CHECK(std::equal(actual,actual+q.size(),static_cast<const float*>(out.contents())));
            CHECK(std::equal(actual,actual+q.size(),static_cast<const float*>(direct_out.contents())));
        }
        for (const auto range:ranges) {
            std::vector<double> scores(range.length);
            for (uint32_t i=0;i<range.length;++i) {
                const auto row=range.offset+i;
                for (uint32_t j=0;j<range.length;++j) {
                    double sum=0;
                    for (uint32_t h=0;h<width;++h) sum+=double(q[row*width+h])*k[(range.offset+j)*width+h];
                    scores[j]=sum*p.scale;
                }
                const auto max=*std::max_element(scores.begin(),scores.end());
                for (auto& s:scores) s=std::exp(s-max);
                const auto total=std::accumulate(scores.begin(),scores.end(),0.0);
                std::array<double,width> expected{};
                for (uint32_t j=0;j<range.length;++j) for (uint32_t h=0;h<width;++h)
                    expected[h]+=scores[j]*v[(range.offset+j)*width+h];
                for (uint32_t h=0;h<width;++h) near(actual[row*width+h],float(expected[h]/total),.001f*magnitude);
            }
        }
    };
    for (const auto t:{1u,15u,16u,17u,31u,32u,33u,437u,438u}) run(std::array{t},1);
    run(std::array{17u,33u},1);
    run(std::array{31u,17u},240'000);
}

void paged_causality(const Device& d,const Pipelines& pipes) {
    constexpr uint32_t hd=128,qh=8,kh=4,page=16,rows=3;
    constexpr uint32_t side=page*kh*hd*sizeof(uint16_t);
    auto storage=d.shared(4*side),offsets=d.shared(2*sizeof(uint64_t)),slot=d.shared(sizeof(CacheSlot));
    auto state=d.shared(sizeof(DecodeState)),selected=d.shared(4);
    auto* page_table=static_cast<uint64_t*>(offsets.contents());
    page_table[0]=0;page_table[1]=2*side;
    *static_cast<CacheSlot*>(slot.contents())={0,side,0,0,0,0};
    *static_cast<DecodeState*>(state.contents())={15,0,0,0,0,32,7,3};
    *static_cast<uint32_t*>(selected.contents())=0;
    std::memset(storage.contents(),0,storage.bytes);
    auto* bytes=static_cast<std::byte*>(storage.contents());
    for (uint32_t pos=0;pos<2*page;++pos) {
        const auto offset=page_table[pos/page]+side+(pos%page)*kh*hd*2;
        auto* row=reinterpret_cast<_Float16*>(bytes+offset);
        for (uint32_t head=0;head<kh;++head)
            std::fill_n(row+head*hd,hd,_Float16(pos>=18 ? 9000 : pos+1+head*10));
    }
    const auto q=copy(d,std::vector<float>(rows*qh*hd)),out=d.shared(rows*qh*hd*4);
    Dispatch p{};
    p.heads=qh;p.kv_heads=kh;p.head_dim=hd;p.scale=0.5f;p.origin=rows;
    Commands cmd(d,pipes);
    cmd.groups("dec_attn_self_f16",{q,storage,slot,state,out,selected,offsets},MTLSizeMake(kh,rows,1),128,&p,sizeof(p));
    cmd.finish();
    const auto* actual=static_cast<const float*>(out.contents());
    for (uint32_t row=0;row<rows;++row) for (uint32_t head=0;head<qh;++head)
        for (uint32_t col=0;col<hd;++col)
            near(actual[(row*qh+head)*hd+col],float(17+row)/2+float(head/2)*10,1e-6f);
}

void full_decode_attention(const Device& d,const Pipelines& pipes) {
    constexpr uint32_t heads=8,kv_heads=4,width=128,prompt=3,slots=4,rows=slots*prompt;
    const std::array lengths{438u,17u,1u,404u};
    constexpr uint32_t self_tokens=19;
    std::array<CacheSlot,slots> descriptors{};
    size_t storage=0;
    for (uint32_t i=0;i<slots;++i) {
        auto& cache=descriptors[i];
        cache.frames=lengths[i];
        cache.cross_key=storage;storage+=size_t(cache.frames)*heads*width*4;
        cache.cross_value=storage;storage+=size_t(cache.frames)*heads*width*4;
        cache.key=storage;storage+=self_tokens*kv_heads*width*2;
        cache.value=storage;storage+=self_tokens*kv_heads*width*2;
    }
    auto kv=d.shared(storage),map=d.shared(sizeof(descriptors)),state=d.shared(slots*sizeof(DecodeState)),selected=d.shared(slots*4);
    std::memcpy(map.contents(),descriptors.data(),sizeof(descriptors));
    auto base=static_cast<std::byte*>(kv.contents());
    // Non-periodic scores expose rounding differences in the final split reduction.
    uint32_t seed=219815;
    auto sample=[&] {
        seed=1664525u*seed+1013904223u;
        return float(seed>>8)*0x1p-23f-1.0f;
    };
    for (uint32_t i=0;i<slots;++i) {
        const auto slot=descriptors[i];
        auto* k=reinterpret_cast<float*>(base+slot.cross_key);
        auto* v=reinterpret_cast<float*>(base+slot.cross_value);
        for (uint32_t j=0;j<slot.frames*heads*width;++j) {
            k[j]=sample();
            v[j]=sample();
        }
        auto* half_k=reinterpret_cast<_Float16*>(base+slot.key);
        auto* half_v=reinterpret_cast<_Float16*>(base+slot.value);
        for (uint32_t j=0;j<self_tokens*kv_heads*width;++j) {
            half_k[j]=_Float16(float(int(j%19)-9)/32);
            half_v[j]=_Float16(j/(kv_heads*width)>=18 ? 1200 : float(i+1)+float(j%23)/64);
        }
    }
    auto* slots_state=static_cast<DecodeState*>(state.contents());
    std::fill_n(slots_state,slots,DecodeState{15,0,0,0,0,32,7,3});
    slots_state[1].stopped=1;
    const uint32_t order[]{1,2,0,3};
    std::memcpy(selected.contents(),order,sizeof(order));
    std::vector<float> query(size_t(rows)*heads*width);
    std::generate(query.begin(),query.end(),sample);
    const auto q=copy(d,query),reference=d.shared(q.bytes),result=d.shared(q.bytes);
    const auto partial=d.shared(size_t(rows)*heads*4*FullCrossPartialFloats*sizeof(float));
    std::vector<float> q_gamma_host(width);
    for (uint32_t i=0;i<width;++i) q_gamma_host[i]=(i&1 ? -1.0f : 1.0f)*(0.45f+0.013f*float(i));
    const auto q_gamma=copy(d,q_gamma_host);
    Dispatch p{};
    p.heads=heads;p.kv_heads=heads;p.head_dim=width;p.origin=prompt;p.scale=1/std::sqrt(float(width));p.flags=0;
    const auto grid=MTLSizeMake(heads,rows,1);
    Commands ref(d,pipes);
    ref.groups("decode_cross",{q,kv,map,state,reference,selected,q_gamma},grid,128,&p,sizeof(p));
    ref.finish();
    for (const auto splits:{2u,4u}) {
        p.extent=splits;
        Commands cmd(d,pipes);
        cmd.groups("decode_cross_partial",{q,kv,map,state,selected,partial},MTLSizeMake(heads,rows,splits),128/splits,&p,sizeof(p));
        cmd.groups("decode_cross_merge",{partial,result},grid,32,&p,sizeof(p));
        cmd.finish();
        for (size_t i=0;i<query.size();++i)
            near(static_cast<const float*>(result.contents())[i],static_cast<const float*>(reference.contents())[i],.00001f);
        for (uint32_t i=0;i<prompt*heads*width;++i) near(static_cast<const float*>(result.contents())[i],0,0);
        if (splits==2) {
            auto fused=d.shared(q.bytes);
            Commands check(d,pipes);
            check.groups("decode_cross_fused",{q,kv,map,state,selected,fused,q_gamma},grid,128,&p,sizeof(p));
            check.finish();
            CHECK(std::memcmp(fused.contents(),result.contents(),result.bytes)==0);
        }
    }
    Commands exact(d,pipes);
    p.extent=4;
    exact.groups("decode_cross_partial_exact",{q,kv,map,state,selected,partial},MTLSizeMake(heads,rows,2),64,&p,sizeof(p));
    exact.groups("decode_cross_merge",{partial,result},grid,32,&p,sizeof(p));
    exact.finish();
    CHECK(std::memcmp(reference.contents(),result.contents(),result.bytes)==0);
    // Test scatter into byte-addressed half slots, then check both readers against FP64 softmax.
    auto halves=descriptors;
    std::array<uint32_t,slots> starts{};
    std::exclusive_scan(lengths.begin(),lengths.end(),starts.begin(),0u);
    for (auto& slot:halves) {slot.cross_key/=2;slot.cross_value/=2;}
    auto half_map=d.shared(sizeof(halves)),offsets=d.shared(sizeof(starts)),packed=d.shared(storage/2);
    std::memcpy(half_map.contents(),halves.data(),sizeof(halves));
    std::memcpy(offsets.contents(),starts.data(),sizeof(starts));
    const auto blocks=(starts.back()+lengths.back())*heads;
    std::vector<float> raw(blocks*width),values(raw.size());
    std::generate(raw.begin(),raw.end(),sample);
    std::generate(values.begin(),values.end(),sample);
    // One frame exposes the half boundaries without a softmax reduction masking conversion errors.
    const auto single=starts[2]*heads*width;
    values[single]=65504;values[single+1]=-65504;
    values[single+2]=1.0f+0x1p-11f;values[single+3]=1.0f+3*0x1p-11f;
    auto keys=copy(d,raw),v=copy(d,values),gamma=copy(d,std::vector<float>(width,1));
    p.rows=slots;p.epsilon=1e-5f;p.flags=1;
    Commands half(d,pipes);
    half.groups("cross_scatter",{keys,v,gamma,packed,half_map,offsets},MTLSizeMake(blocks,1,1),32,&p,sizeof(p));
    p.flags=0;
    half.groups("decode_cross_f16",{q,packed,half_map,state,reference,selected,q_gamma},grid,128,&p,sizeof(p));
    half.groups("decode_cross_fused_f16",{q,packed,half_map,state,selected,result,q_gamma},grid,128,&p,sizeof(p));
    auto merged=d.shared(q.bytes);
    p.extent=4;
    half.groups("decode_cross_fused_f16",{q,packed,half_map,state,selected,partial,q_gamma},
                MTLSizeMake(heads,rows,p.extent),256,&p,sizeof(p));
    half.groups("decode_cross_merge",{partial,merged},grid,32,&p,sizeof(p));
    half.finish();
    for (uint32_t row=0;row<rows;++row) for (uint32_t h=0;h<heads;++h) {
        const auto slot=order[row/prompt],idx=(row*heads+h)*width;
        const auto frames=slots_state[slot].stopped ? 0 : lengths[slot];
        const auto* bytes=static_cast<const std::byte*>(packed.contents());
        auto k=reinterpret_cast<const _Float16*>(bytes+halves[slot].cross_key);
        auto value=reinterpret_cast<const _Float16*>(bytes+halves[slot].cross_value);
        std::vector<double> scores(frames);
        double peak=-INFINITY;
        for (uint32_t t=0;t<frames;++t) {
            const auto off=(h*frames+t)*width,src=((starts[slot]+t)*heads+h)*width;
            double ss=0;
            for (uint32_t i=0;i<width;++i) ss+=double(raw[src+i])*raw[src+i];
            const double scale=1/std::sqrt(ss/width+p.epsilon);
            for (uint32_t i=0;i<width;++i) {
                const auto dst=off+(i%32)*4+i/32;
                near(float(k[dst]),float(raw[src+i]*scale),.001f);
                near(float(value[dst]),float(_Float16(values[src+i])),0);
                scores[t]+=double(query[idx+i])*double(k[dst]);
            }
            scores[t]*=p.scale;
            peak=std::max(peak,scores[t]);
        }
        double mass=0;
        for (auto& a:scores) {a=std::exp(a-peak);mass+=a;}
        for (uint32_t i=0;i<width;++i) {
            double sum=0;
            for (uint32_t t=0;t<frames;++t) sum+=scores[t]*double(value[(h*frames+t)*width+(i%32)*4+i/32]);
            const float expected=mass ? float(sum/mass) : 0;
            for (auto buf:{reference,result,merged}) near(static_cast<float*>(buf.contents())[idx+i],expected,1e-5f);
        }
    }
    // Verify fused Cross-Q RMS (p.flags = 1) matches standalone rms + unfused attention bit-for-bit
    // on both Prefill (decode_cross / decode_cross_f16) and Generation (decode_cross_fused / _f16).
    {
        auto q_normed=d.shared(q.bytes);
        auto unfused_f32=d.shared(q.bytes),fused_f32=d.shared(q.bytes);
        auto unfused_gen_f32=d.shared(q.bytes),fused_gen_f32=d.shared(q.bytes);
        auto unfused_f16=d.shared(q.bytes),fused_f16=d.shared(q.bytes);
        auto unfused_gen_f16=d.shared(q.bytes),fused_gen_f16=d.shared(q.bytes);
        p.epsilon=1e-5f;
        Commands norm_cmd(d,pipes);
        rms(norm_cmd,q,q_gamma,q_normed,rows*heads,width,p.epsilon);
        p.flags=0;
        norm_cmd.groups("decode_cross",{q_normed,kv,map,state,unfused_f32,selected,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.groups("decode_cross_fused",{q_normed,kv,map,state,selected,unfused_gen_f32,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.groups("decode_cross_f16",{q_normed,packed,half_map,state,unfused_f16,selected,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.groups("decode_cross_fused_f16",{q_normed,packed,half_map,state,selected,unfused_gen_f16,q_gamma},grid,128,&p,sizeof(p));
        p.flags=1;
        norm_cmd.groups("decode_cross",{q,kv,map,state,fused_f32,selected,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.groups("decode_cross_fused",{q,kv,map,state,selected,fused_gen_f32,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.groups("decode_cross_f16",{q,packed,half_map,state,fused_f16,selected,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.groups("decode_cross_fused_f16",{q,packed,half_map,state,selected,fused_gen_f16,q_gamma},grid,128,&p,sizeof(p));
        norm_cmd.finish();
        CHECK(std::memcmp(unfused_f32.contents(),fused_f32.contents(),q.bytes)==0);
        CHECK(std::memcmp(unfused_gen_f32.contents(),fused_gen_f32.contents(),q.bytes)==0);
        CHECK(std::memcmp(unfused_f16.contents(),fused_f16.contents(),q.bytes)==0);
        CHECK(std::memcmp(unfused_gen_f16.contents(),fused_gen_f16.contents(),q.bytes)==0);
    }
    // Realistic Generation shape (origin=1, rows=slots=4) with out-of-order selection,
    // stopped slot 1, 1-frame slot 2, non-constant gamma, and a near-zero energy head.
    {
        std::vector<float> q_gen(size_t(slots)*heads*width);
        std::generate(q_gen.begin(),q_gen.end(),sample);
        // Make head 0 of slot 0 (row 2, 438 frames) near-zero energy to exercise epsilon handling.
        for (uint32_t i=0;i<width;++i) q_gen[(2*heads+0)*width+i]=1e-4f*(i&1 ? -1.0f : 1.0f);
        auto qg=copy(d,q_gen),qg_normed=d.shared(qg.bytes);
        auto unfused_f32=d.shared(qg.bytes),fused_f32=d.shared(qg.bytes);
        auto unfused_gen_f32=d.shared(qg.bytes),fused_gen_f32=d.shared(qg.bytes);
        auto unfused_f16=d.shared(qg.bytes),fused_f16=d.shared(qg.bytes);
        auto unfused_gen_f16=d.shared(qg.bytes),fused_gen_f16=d.shared(qg.bytes);
        const auto gen_grid=MTLSizeMake(heads,slots,1);
        const auto saved_origin=p.origin;
        p.origin=1;p.epsilon=1e-5f;
        Commands gen_cmd(d,pipes);
        rms(gen_cmd,qg,q_gamma,qg_normed,slots*heads,width,p.epsilon);
        p.flags=0;
        gen_cmd.groups("decode_cross",{qg_normed,kv,map,state,unfused_f32,selected,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.groups("decode_cross_fused",{qg_normed,kv,map,state,selected,unfused_gen_f32,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.groups("decode_cross_f16",{qg_normed,packed,half_map,state,unfused_f16,selected,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.groups("decode_cross_fused_f16",{qg_normed,packed,half_map,state,selected,unfused_gen_f16,q_gamma},gen_grid,128,&p,sizeof(p));
        p.flags=1;
        gen_cmd.groups("decode_cross",{qg,kv,map,state,fused_f32,selected,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.groups("decode_cross_fused",{qg,kv,map,state,selected,fused_gen_f32,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.groups("decode_cross_f16",{qg,packed,half_map,state,fused_f16,selected,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.groups("decode_cross_fused_f16",{qg,packed,half_map,state,selected,fused_gen_f16,q_gamma},gen_grid,128,&p,sizeof(p));
        auto specialized=d.shared(qg.bytes);
        gen_cmd.groups("decode_cross_128",{qg,kv,map,state,specialized,selected,q_gamma},gen_grid,128,&p,sizeof(p));
        gen_cmd.finish();
        CHECK(std::memcmp(specialized.contents(),fused_f32.contents(),qg.bytes)==0);
        p.origin=saved_origin;
        CHECK(std::memcmp(unfused_f32.contents(),fused_f32.contents(),qg.bytes)==0);
        CHECK(std::memcmp(unfused_gen_f32.contents(),fused_gen_f32.contents(),qg.bytes)==0);
        CHECK(std::memcmp(unfused_f16.contents(),fused_f16.contents(),qg.bytes)==0);
        CHECK(std::memcmp(unfused_gen_f16.contents(),fused_gen_f16.contents(),qg.bytes)==0);
    }
    p.flags=0;
    p.kv_heads=kv_heads;
    Commands self(d,pipes);
    self.groups("decode_self_gqa",{q,kv,map,state,reference,selected,q_gamma},grid,128,&p,sizeof(p));
    self.groups("decode_self_pair",{q,kv,map,state,result,selected},MTLSizeMake(kv_heads,rows,1),128,&p,sizeof(p));
    self.finish();
    CHECK(std::memcmp(reference.contents(),result.contents(),result.bytes)==0);
}

void direct_and_nan_poison(const Device& d,const Pipelines& pipes) {
    // Verify runtime lane probe and NaN-poisoned tail bounds for direct/wide kernels.
    const char* force_fail=std::getenv("SILICONPACE_FORCE_LANE_PROBE_FAIL");
    const bool expect_ok=!(force_fail && std::string_view(force_fail)=="1");
    CHECK(pipes.direct_lane_ok()==expect_ok);
    constexpr uint32_t in=256,out=128,canary_elems=64;
    const uint32_t stride=row_bytes(WeightType::q8_0,in);
    auto weights=d.shared(size_t(stride)*out);
    auto* wdata=static_cast<std::byte*>(weights.contents());
    for (size_t i=0;i<weights.bytes;i+=34) {
        const _Float16 scale=0.002f;
        std::memcpy(wdata+i,&scale,2);
        for (size_t j=2;j<34;++j) wdata[i+j]=std::byte((i*3+j*7)%255);
    }
    constexpr uint32_t qnan=0x7fc00000u,canary=0xdeadu;
    for (uint32_t rows:{3u,7u,8u}) {
        std::vector<float> input(size_t(rows)*in);
        for (size_t i=0;i<input.size();++i) input[i]=float(int(i%37)-18)*0.25f;
        auto x=copy(d,input),res=copy(d,std::vector<float>(size_t(rows)*out,0.5f));
        auto got=d.shared((size_t(rows)*out+canary_elems)*4),ref=d.shared(size_t(rows)*out*4);
        auto* gp=static_cast<uint32_t*>(got.contents());
        std::fill_n(gp,size_t(rows)*out,qnan);
        std::fill_n(gp+size_t(rows)*out,canary_elems,canary);
        Dispatch p{};
        p.rows=rows;p.in_width=in;p.out_width=out;p.weight_stride=stride;p.flags=2;p.scale=1.0f;
        Commands cmd(d,pipes);
        cmd.groups("dec_mma8_q8_0",{x,weights,res,res,ref},MTLSizeMake(out/64,1,1),128,&p,sizeof(p));
        cmd.groups("dec_mma8_direct_q8_0",{x,weights,res,res,got},MTLSizeMake(out/64,1,1),128,&p,sizeof(p));
        cmd.finish();
        const auto* gf=static_cast<const float*>(got.contents());
        const auto* rf=static_cast<const float*>(ref.contents());
        for (size_t i=0;i<size_t(rows)*out;++i) {
            CHECK(std::isfinite(gf[i]));
            near(gf[i],rf[i],1e-3f);
        }
        for (size_t i=0;i<canary_elems;++i) CHECK(gp[size_t(rows)*out+i]==canary);
    }
    // Direct Q4 reads both nibbles from each 18-byte block, including a partial row tile.
    {
        Dispatch p{};
        p.rows=7;p.in_width=in;p.out_width=out;p.weight_stride=row_bytes(WeightType::q4_0,in);
        auto packed=d.shared(p.weight_stride*out);
        auto* bytes=static_cast<uint8_t*>(packed.contents());
        for (size_t i=0;i<packed.bytes;i+=18) {
            const _Float16 scale=0.01f*(1+i%7);
            std::memcpy(bytes+i,&scale,2);
            for (size_t j=2;j<18;++j) bytes[i+j]=uint8_t(i*13+j*37);
        }
        std::vector<float> input(p.rows*in);
        for (size_t i=0;i<input.size();++i) input[i]=float(int(i%37)-18)*0.25f;
        auto x=copy(d,input),ref=d.shared(p.rows*out*4),got=d.shared(ref.bytes);
        Commands cmd(d,pipes);
        cmd.groups("dec_mma8_q4_0",{x,packed,x,x,ref},MTLSizeMake(out/64,1,1),128,&p,sizeof(p));
        cmd.groups("dec_mma8_direct_q4_0",{x,packed,x,x,got},MTLSizeMake(out/64,1,1),128,&p,sizeof(p));
        cmd.finish();
        for (size_t i=0;i<p.rows*out;++i)
            near(static_cast<float*>(got.contents())[i],static_cast<float*>(ref.contents())[i],1e-3f);
    }
    // Verify dense(..., fast_decode=true) routes to dec_mma8_direct_q8_0 iff lane probe succeeded
    // and neither direct override env var disables it.
    {
        auto direct_flag_val=[](const char* name,bool fallback) {
            const char* v=std::getenv(name);
            if (v && (std::string_view(v)=="1" || std::string_view(v)=="on")) return true;
            if (v && (std::string_view(v)=="0" || std::string_view(v)=="off")) return false;
            return fallback;
        };
        const bool direct_dec8=direct_flag_val("PACETRANSCRIBE_DIRECT_DEC8",
                                               direct_flag_val("PACETRANSCRIBE_APPLE9_DIRECT",true));
        const bool expect_direct=expect_ok && direct_dec8;
        constexpr uint32_t rows=7;
        std::vector<float> input(size_t(rows)*in);
        for (size_t i=0;i<input.size();++i) input[i]=float(int(i%37)-18)*0.25f;
        auto x=copy(d,input),res=copy(d,std::vector<float>(size_t(rows)*out,0.5f));
        auto got=d.shared(size_t(rows)*out*4),ref=d.shared(size_t(rows)*out*4);
        std::string json;
        {
            Counters counters(true);
            Commands cmd(d,pipes);
            dense(cmd,x,weights,res,res,ref,rows,in,out,WeightType::q8_0,2,1.0f,true,0,false);
            dense(cmd,x,weights,res,res,got,rows,in,out,WeightType::q8_0,2,1.0f,true,0,true);
            cmd.finish();
            json=counters.json();
        }
        if (expect_direct) {
            CHECK(json.find("\"dec_mma8_direct_q8_0\"")!=std::string::npos);
        } else {
            CHECK(json.find("\"dec_mma8_direct_q8_0\"")==std::string::npos);
            CHECK(json.find("\"dec_mma8_q8_0\"")!=std::string::npos);
        }
        const auto* gf=static_cast<const float*>(got.contents());
        const auto* rf=static_cast<const float*>(ref.contents());
        for (size_t i=0;i<size_t(rows)*out;++i) {
            CHECK(std::isfinite(gf[i]));
            near(gf[i],rf[i],5e-3f);
        }
    }
    // Check decode_down64_q8_0 tail rows (33, 63, 64) with NaN poisoning + canary.
    {
        constexpr uint32_t d_in=3072,d_out=1024;
        const uint32_t d_stride=row_bytes(WeightType::q8_0,d_in);
        auto dw=d.shared(size_t(d_stride)*d_out);
        auto* dp=static_cast<std::byte*>(dw.contents());
        for (size_t i=0;i<dw.bytes;i+=34) {
            const _Float16 scale=0.001f;
            std::memcpy(dp+i,&scale,2);
            for (size_t j=2;j<34;++j) dp[i+j]=std::byte((i+j*5)%255);
        }
        for (uint32_t rows:{33u,63u,64u}) {
            std::vector<float> input(size_t(rows)*d_in);
            for (size_t i=0;i<input.size();++i) input[i]=float(int(i%29)-14)*0.1f;
            auto x=copy(d,input),res=copy(d,std::vector<float>(size_t(rows)*d_out,0.25f));
            auto got=d.shared((size_t(rows)*d_out+canary_elems)*4),ref=d.shared(size_t(rows)*d_out*4);
            auto* gp=static_cast<uint32_t*>(got.contents());
            std::fill_n(gp,size_t(rows)*d_out,qnan);
            std::fill_n(gp+size_t(rows)*d_out,canary_elems,canary);
            Dispatch p{};
            p.rows=rows;p.in_width=d_in;p.out_width=d_out;p.weight_stride=d_stride;p.flags=10;p.scale=1.0f;
            Commands cmd(d,pipes);
            dense(cmd,x,dw,res,res,ref,rows,d_in,d_out,WeightType::q8_0,10,1,true);
            cmd.groups("decode_down64_q8_0",{x,dw,res,res,got},MTLSizeMake(d_out/32,1,1),128,&p,sizeof(p));
            cmd.finish();
            const auto* gf=static_cast<const float*>(got.contents());
            for (size_t i=0;i<size_t(rows)*d_out;++i) CHECK(std::isfinite(gf[i]));
            CHECK(std::memcmp(got.contents(),ref.contents(),size_t(rows)*d_out*4)==0);
            for (size_t i=0;i<canary_elems;++i) CHECK(gp[size_t(rows)*d_out+i]==canary);
        }
    }
    // Check enc_gate_packed_q8_0 tail rows (33, 63) with NaN poisoning + canary.
    {
        constexpr uint32_t g_in=128,g_out=64,tiles=g_out/32;
        const uint32_t g_stride=row_bytes(WeightType::q8_0,g_in);
        auto gw=d.shared(size_t(g_stride)*g_out),uw=d.shared(size_t(g_stride)*g_out);
        for (auto buf:{gw,uw}) {
            auto* bp=static_cast<std::byte*>(buf.contents());
            for (size_t i=0;i<buf.bytes;i+=34) {
                const _Float16 scale=0.004f;
                std::memcpy(bp+i,&scale,2);
                for (size_t j=2;j<34;++j) bp[i+j]=std::byte((i+j*3)%255);
            }
        }
        for (uint32_t rows:{33u,63u}) {
            std::vector<float> hx(size_t(rows)*g_in);
            for (size_t i=0;i<hx.size();++i) hx[i]=float(int(i%17)-8)*0.125f;
            std::vector<_Float16> packed(size_t(rows)*g_in);
            for (uint32_t base=0;base<g_in;base+=32)
                for (uint32_t r=0;r<rows;++r)
                    for (uint32_t l=0;l<32;++l)
                        packed[size_t(base)*rows+r*32+l]=_Float16(hx[r*g_in+base+l]);
            auto x=d.shared(packed.size()*sizeof(_Float16)),dummy=d.shared(g_out*4);
            std::memcpy(x.contents(),packed.data(),packed.size()*sizeof(_Float16));
            auto out_buf=d.shared((size_t(rows)*g_out+canary_elems)*4);
            auto tmax_buf=d.shared((size_t(rows)*tiles+canary_elems)*4);
            auto* op=static_cast<uint32_t*>(out_buf.contents());
            auto* tp=static_cast<uint32_t*>(tmax_buf.contents());
            std::fill_n(op,size_t(rows)*g_out,qnan);
            std::fill_n(op+size_t(rows)*g_out,canary_elems,canary);
            std::fill_n(tp,size_t(rows)*tiles,qnan);
            std::fill_n(tp+size_t(rows)*tiles,canary_elems,canary);
            Dispatch p{};
            p.rows=rows;p.in_width=g_in;p.out_width=g_out;p.weight_stride=g_stride;p.flags=0;
            Commands cmd(d,pipes);
            cmd.groups("enc_gate_packed_q8_0",{x,gw,uw,dummy,dummy,out_buf,tmax_buf},
                       MTLSizeMake(tiles,(rows+63)/64,1),256,&p,sizeof(p));
            cmd.finish();
            const auto* of=static_cast<const float*>(out_buf.contents());
            const auto* tf=static_cast<const float*>(tmax_buf.contents());
            for (size_t i=0;i<size_t(rows)*g_out;++i) CHECK(std::isfinite(of[i]));
            for (size_t i=0;i<size_t(rows)*tiles;++i) CHECK(std::isfinite(tf[i]) && tf[i]>=0);
            for (size_t i=0;i<canary_elems;++i) {
                CHECK(op[size_t(rows)*g_out+i]==canary);
                CHECK(tp[size_t(rows)*tiles+i]==canary);
            }
        }
    }
}

}
int main(int argc,char** argv) {
    @autoreleasepool {
        CHECK(argc==2);
        {
            Counters counters(true);
            {
                std::string stage="temporary_stage";
                counters.stage(stage);
                std::string kernel="format_specialized_kernel_name";
                counters.dispatch(kernel,1,32);
                std::fill(kernel.begin(),kernel.end(),'x');
                std::fill(stage.begin(),stage.end(),'x');
            }
            counters.dispatch(std::string("format_specialized_kernel_name"),2,64);
            const auto json=counters.json();
            CHECK(json.find("\"format_specialized_kernel_name\":{\"dispatches\":2")!=std::string::npos);
            CHECK(json.find("\"temporary_stage\":{\"dispatches\":2")!=std::string::npos);
        }
        Device d;
        Pipelines pipes(d,argv[1]);
        CHECK(pipes.precompiled()==(sizeof(shader_library)>1));
        CHECK(Pipelines(d,argv[1]).hits()>0);
        gemms(d,pipes);
#if FLASH_HAS_GGML_ORACLE
        quant_numerics(d,pipes);
        cache_quantization(d,pipes);
#endif
        wide_down(d,pipes);
        direct_and_nan_poison(d,pipes);
        projection_orientation(d,pipes);
        wide_fused_gate(d,pipes);
        packed_q8_gate(d,pipes);
        packed_isolation(d,pipes);
        mma_attention_boundaries<160>(d,pipes);
        mma_attention_boundaries<96>(d,pipes);
        argmax_and_rms(d,pipes);
        paged_causality(d,pipes);
        full_decode_attention(d,pipes);
        auto gate=copy(d,std::array{400.0f}),up=copy(d,std::array{300.0f});
        auto down=copy(d,std::array{0.25f}), result=d.shared(256),pad=d.shared(256);
        Commands cmd(d,pipes);
        cmd.threads("gate_up_swiglu",{gate,up},1);
        dense(cmd,gate,down,pad,pad,result,1,1,1,WeightType::f32);
        cmd.finish();
        near(*static_cast<float*>(gate.contents()),120000.0f,0.01f);
        near(*static_cast<float*>(result.contents()),30000.0f,0.01f);

        const std::array input{1.f,-2.f,3.f,4.f,1.f,-2.f,3.f,4.f};
        auto q=copy(d,input),gamma=copy(d,std::array{1.f,1.f,1.f,1.f});
        Commands rot(d,pipes);
        rope(rot,q,gamma,pad,2,1,4,2.44140625e-10f,10000,false);
        rot.finish();
        auto* qp=static_cast<float*>(q.contents());
        const float rms=std::sqrt((1.f+4+9+16)/4);
        near(qp[4],(std::cos(1.0f)-3*std::sin(1.0f))/rms,1e-6f);
        near(qp[5],(-2*std::cos(.01f)-4*std::sin(.01f))/rms,1e-6f);

        auto query=copy(d,std::array{1.f,1.f,1.f,1.f});
        auto keys=copy(d,std::array{1.f,1.f,1.f,1.f,-1.f,-1.f,-1.f,-1.f});
        auto vals=copy(d,std::array{4.f,3.f,2.f,1.f,0.f,-1.f,-2.f,-3.f});
        Dispatch p{};
        p.heads=p.kv_heads=1;p.head_dim=4;p.keys=2;p.scale=.5f;
        Commands att(d,pipes);
        att.groups("flash_enc",{query,keys,vals,result},MTLSizeMake(1,1,1),32,&p,sizeof(p));
        att.finish();
        const auto probability=1/(1+std::exp(-4.0f));
        near(*static_cast<float*>(result.contents()),4*probability,1e-6f);

        const float s=2/std::sqrt(4+1e-5f),b=(.3f-.2f)*s+.1f;
        auto g=copy(d,std::array{1.f,0.f,2.f,0.f,3.f,0.f});
        auto weights=copy(d,std::array{.2f*s,.3f*s,.5f*s}),bias=copy(d,std::array{b});
        p.rows=3;p.in_width=1;p.kernel_width=3;
        Commands conv(d,pipes);
        conv.threads("conv_glu_dw_silu",{g,weights,bias,result},3,&p);
        conv.finish();
        const float value=s*(.2f*.5f+.3f+ .5f*1.5f)+b;
        near(static_cast<float*>(result.contents())[1],value/(1+std::exp(-value)),1e-6f);
    }
}
