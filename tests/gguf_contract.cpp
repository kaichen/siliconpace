#include "model/cohere.hpp"
#include "test.hpp"
#include <array>
#include <fstream>
#include <span>

using namespace flash;
namespace {
struct Fixture {
    std::vector<char> kv,dir,data;
    uint64_t n_kv=0,n_tensors=0;
    template<class T> static void add(std::vector<char>& out,T v) {
        const auto* p=reinterpret_cast<const char*>(&v);
        out.insert(out.end(),p,p+sizeof(v));
    }
    static void text(std::vector<char>& out,std::string_view s) {
        add(out,uint64_t(s.size()));out.insert(out.end(),s.begin(),s.end());
    }
    template<class T> void meta(std::string_view key,uint32_t type,T value) {
        text(kv,key);add(kv,type);add(kv,value);++n_kv;
    }
    void shape(std::string_view name,std::initializer_list<uint64_t> dims,WeightType type=WeightType::f32) {
        text(dir,name);add(dir,uint32_t(dims.size()));
        size_t bytes=row_bytes(type,*dims.begin());
        for (auto n:dims) add(dir,n);
        for (const auto n:std::span(dims.begin()+1,dims.end())) bytes*=n;
        add(dir,uint32_t(type));data.resize((data.size()+63)&~size_t(63));
        add(dir,uint64_t(data.size()));data.resize(data.size()+bytes);
        ++n_tensors;
    }
    std::vector<char> binary() {
        std::vector<char> file={'G','G','U','F'};
        add(file,3u);add(file,n_tensors);add(file,n_kv);
        file.insert(file.end(),kv.begin(),kv.end());file.insert(file.end(),dir.begin(),dir.end());
        file.resize((file.size()+63)&~size_t(63));
        file.insert(file.end(),data.begin(),data.end());
        return file;
    }
};
void save(const std::filesystem::path& file,std::span<const char> bytes) {
    std::ofstream output(file,std::ios::binary);
    output.write(bytes.data(),bytes.size());
    CHECK(output.good());
}
void fused_fixture(const std::filesystem::path& path) {
    Fixture f;
    f.meta("general.alignment",4,64u);
    Fixture::text(f.kv,"general.architecture");
    Fixture::add(f.kv,8u);
    Fixture::text(f.kv,"cohere-transcribe-v2");
    ++f.n_kv;
    f.meta("tokenizer.ggml.eos_token_id",4,3u);
    const std::pair<const char*,uint32_t> dimensions[]{
        {"vocab_size",32},{"encoder.n_layers",1},{"encoder.d_model",8},{"encoder.ffn_dim",16},
        {"encoder.n_heads",1},{"encoder.conv_kernel",3},{"encoder.subsampling_channels",256},
        {"decoder.n_layers",1},{"decoder.d_model",8},{"decoder.ffn_dim",16},{"decoder.n_heads",2},
        {"decoder.n_kv_heads",1},{"decoder.head_dim",4},{"decoder.max_ctx",32},{"decoder.max_length",16},
        {"audio.sample_rate",16000},{"audio.n_mels",128},{"audio.n_fft",512},{"audio.hop_length",160},
        {"audio.win_length",400},{"audio.max_clip_s",35},{"audio.overlap_chunk_s",5}};
    const std::string prefix="cohere_transcribe_v2.";
    for (auto [key,value]:dimensions) f.meta(prefix+key,4,value);
    for (auto name:{"encoder.rms_norm_eps","decoder.rms_norm_eps"}) f.meta(prefix+name,6,0x1.0c6f7ap-32f);
    for (auto name:{"encoder.rope_theta","decoder.rope_theta"}) f.meta(prefix+name,6,10000.0f);
    f.meta(prefix+"encoder.ff_residual_scale",6,0.5f);
    f.meta(prefix+"audio.preemphasis",6,0.97f);
    f.shape("fe.mel_fb",{257,128});f.shape("fe.window",{400});
    for (int i:{0,2,3,5,6}) {
        const std::string base="enc.pre.conv."+std::to_string(i);
        if (i==3 || i==6) f.shape(base+".weight",{1,1,256,256});
        else f.shape(base+".weight",{3,3,1,256});
        f.shape(base+".bias",{256});
    }
    f.shape("enc.pre.out.weight",{4096,8});f.shape("enc.pre.out.bias",{8});
    f.shape("enc.out_norm.weight",{8});f.shape("enc.bridge.weight",{8,8});
    f.shape("dec.emb.weight",{8,32});f.shape("dec.out_norm.weight",{8});
    const std::string e="enc.blk.0.",d="dec.blk.0.";
    for (auto block:{"ff1.","ff2."}) {
        f.shape(e+block+"norm.weight",{8});
        f.shape(e+block+"gate_up.weight",{8,32});
        f.shape(e+block+"gate_up.bias",{32});
        f.shape(e+block+"down.weight",{16,8});
        f.shape(e+block+"down.bias",{8});
    }
    for (auto key:{"attn.norm.weight","attn.q_norm.weight","attn.k_norm.weight","attn.out.bias",
                   "conv.norm.weight","conv.pw2.bias","conv.dw.bias","conv.bn.weight","conv.bn.bias",
                   "conv.bn.mean","conv.bn.var"}) f.shape(e+key,{8});
    f.shape(e+"attn.qkv.weight",{8,24});f.shape(e+"attn.out.weight",{8,8});
    f.shape(e+"conv.pw1.weight",{8,16});f.shape(e+"conv.pw1.bias",{16});
    f.shape(e+"conv.pw2.weight",{8,8});f.shape(e+"conv.dw.weight",{3,1,8});
    for (auto key:{"attn_norm.weight","cross_norm.weight","ffn_norm.weight"}) f.shape(d+key,{8});
    for (auto key:{"attn_q_norm.weight","attn_k_norm.weight","cross_q_norm.weight","cross_k_norm.weight"})
        f.shape(d+key,{4});
    for (auto key:{"attn_o.weight","cross_q.weight","cross_k.weight","cross_v.weight","cross_o.weight"})
        f.shape(d+key,{8,8});
    f.shape(d+"attn_qkv.weight",{8,16});f.shape(d+"ffn_gate_up.weight",{8,32});f.shape(d+"ffn_down.weight",{16,8});
    auto bytes=f.binary();save(path,bytes);
}
}
int main() {
    Temp tmp;
    Fixture primitive;
    primitive.meta("general.alignment",4,64u);
    primitive.shape("q8",{32,5},WeightType::q8_0);
    primitive.shape("q4",{32,1},WeightType::q4_0);
    primitive.shape("q4k",{256,1},WeightType::q4_k);
    primitive.shape("half",{32,1},WeightType::f16);
    const auto path=tmp.dir/"test.gguf";
    auto bytes=primitive.binary();
    save(path,bytes);
    {
        Gguf g(path);
        CHECK(g.alignment()==64 && g.tensor("q8").offset%64==0);
        CHECK(g.tensor("q8").bytes==170 && g.tensor("q4").bytes==18 && g.tensor("q4k").bytes==144);
        CHECK(g.tensor("half").bytes==64);
    }
    bytes.pop_back();save(path,bytes);
    bool threw=false;
    try {Gguf truncated(path);} catch(const std::runtime_error&) {threw=true;}
    CHECK(threw);
    fused_fixture(path);
    Cohere fused(path);
    CHECK(fused.encoder[0].k.first==8 && fused.encoder[0].v.first==16);
    CHECK(fused.encoder[0].ff1.up.first==16 && fused.encoder[0].ff1.up_bias_first==16);
    CHECK(fused.decoder[0].k.first==8 && fused.decoder[0].v.first==12);
    CHECK(fused.alignment_head_bytes==0);
    const auto file=root/"models/cohere-transcribe-2-q8_0.gguf";
    if (std::filesystem::exists(file)) {
        Cohere full(file);
        CHECK(full.encoder.size()==48 && full.decoder.size()==8);
        CHECK(full.encoder[0].q.tensor!=full.encoder[0].k.tensor);
        CHECK(full.enc_eps==2.44140625e-10f && full.dec_eps==2.44140625e-10f);
        CHECK(full.folded.size()*4==2457600 && full.alignment_head_bytes==46656476);
        const auto raw=full.gguf.floats(full.gguf.tensor("enc.blk.0.conv.dw.weight"));
        const auto gamma=full.gguf.floats(full.gguf.tensor("enc.blk.0.conv.bn.weight"));
        const auto var=full.gguf.floats(full.gguf.tensor("enc.blk.0.conv.bn.var"));
        near(full.folded[full.d],raw[1]*(gamma[0]/std::sqrt(var[0]+1e-5f)),1e-7f);
    }
}
