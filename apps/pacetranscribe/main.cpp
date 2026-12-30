#include "engine.hpp"
#include "audio/pcm.hpp"
#include "ane/encoder.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

using flash::RunConfig;
namespace {
void usage(std::ostream& out) {
    out<<"PaceTranscribe · SiliconPace\n"
       <<"pacetranscribe transcribe --model FILE --input FILE --output-dir DIR [options]\n"
       <<"pacetranscribe worker --model FILE [options]  (one JSON request per line)\n"
       <<"  -l, --language CODE|auto  --transcript-mode MODE  --source-url URL\n"
       <<"  --profile compact|throughput  --enc-batch N  --dec-batch N  --k-step 1..16\n"
       <<"  --pace eco|balanced|max  GPU/CPU budget (default balanced, always honors thermal pressure)\n"
       <<"  --chunker legacy|s2  silence split strategy (default legacy)\n"
       <<"  --nano-arena b4|b8  (Nano models, compact profile)\n"
       <<"  --max-new-tokens N  --align none  --ane|--no-ane|--ane-encoder-only  --ane-model-dir DIR  --ane-inflight 1|2\n"
       <<"  --ane-adaptive  Full Q8_0/Q4_0/Q3_K throughput, online ANE/Metal scheduling (10 encoder, 64 decoder, 2 ANE requests)\n"
       <<"  Missing Full encoders build in the background with uv and Xcode. --ane-encoder-only waits.\n"
       <<"  --segments|--no-segments  --pcm-only (accept only 16 kHz mono PCM16 WAV)\n"
       <<"  --shader-cache DIR  --verify-hash  --bench  --bench-families  --materialize-logits\n";
}
uint32_t number(std::string_view text,std::string_view name,uint32_t min,uint32_t max) {
    uint32_t result=0;
    const auto [end,err]=std::from_chars(text.data(),text.data()+text.size(),result);
    if (err!=std::errc{} || end!=text.data()+text.size() || result<min || result>max)
        throw std::runtime_error("invalid "+std::string(name));
    return result;
}
}
int main(int argc,char** argv) {
    try {
        if (argc==3 && std::string_view(argv[1])=="--decode-pcm")
            return flash::decode_upload(argv[2]);
        // The cache worker specializes the compiled model with the same client
        // and path as transcription, before publishing the manifest.
        if (argc==3 && std::string_view(argv[1])=="--preload-ane") {
            flash::AneEncoder::preload(argv[2]);
            return 0;
        }
        if (argc==2 && (std::string_view(argv[1])=="--help" || std::string_view(argv[1])=="-h")) {
            usage(std::cout);
            return 0;
        }
        const bool worker=argc>=2 && std::string_view(argv[1])=="worker";
        if (argc<2 || (!worker && std::string_view(argv[1])!="transcribe")) {
            usage(std::cerr);
            return 2;
        }
        RunConfig c;
        bool explicit_encoder=false,explicit_requests=false;
        c.arguments.assign(argv,argv+argc);
        for (int i=2;i<argc;++i) {
            const std::string_view arg=argv[i];
            auto value=[&]() -> std::string_view {
                if (++i>=argc || std::string_view(argv[i]).starts_with("--"))
                    throw std::runtime_error("missing value for "+std::string(arg));
                return argv[i];
            };
            if (arg=="--model" || arg=="-m") c.model=value();
            else if (arg=="--input" || arg=="-f") c.input=value();
            else if (arg=="--output-dir") c.output=value();
            else if (arg=="--language" || arg=="-l") c.language=value();
            else if (arg=="--transcript-mode") c.mode=value();
            else if (arg=="--source-url") c.source=value();
            else if (arg=="--profile") c.profile=value();
            else if (arg=="--pace") c.pace=value();
            else if (arg=="--chunker") c.chunker=value();
            else if (arg=="--shader-cache") c.shader_cache=value();
            else if (arg=="--enc-batch") {c.enc_batch=number(value(),arg,1,1024);explicit_encoder=true;}
            else if (arg=="--dec-batch") c.dec_batch=number(value(),arg,1,1024);
            else if (arg=="--nano-arena") {
                const auto mode=value();
                if (mode=="b4") c.nano_arena=4;
                else if (mode=="b8") c.nano_arena=8;
                else throw std::runtime_error("--nano-arena requires b4 or b8");
            }
            else if (arg=="--k-step") c.k_step=number(value(),arg,1,16);
            else if (arg=="--max-new-tokens") c.max_new_tokens=number(value(),arg,0,UINT32_MAX);
            else if (arg=="--align") {
                if (value()!="none") throw std::runtime_error("Phase 1 supports --align none");
            } else if (arg=="--ane") c.ane=flash::AneMode::concurrent;
            else if (arg=="--ane-adaptive") c.ane=flash::AneMode::adaptive;
            else if (arg=="--ane-encoder-only") c.ane=flash::AneMode::encoder_only;
            else if (arg=="--no-ane") c.ane=flash::AneMode::off;
            else if (arg=="--ane-model-dir") {
                c.ane_model_dir=value();
                if (c.ane_model_dir.empty()) throw std::runtime_error("empty --ane-model-dir");
            }
            else if (arg=="--ane-inflight") {c.ane_inflight=number(value(),arg,1,2);explicit_requests=true;}
            else if (arg=="--pcm-only") c.pcm_only=true;
            else if (arg=="--segments") c.segments=true;
            else if (arg=="--no-segments") c.segments=false;
            else if (arg=="--verify-hash") c.verify_hash=true;
            else if (arg=="--bench") c.bench=true;
            else if (arg=="--bench-families") c.bench=c.bench_families=true;
            else if (arg=="--materialize-logits") c.materialize_logits=true;
            else if (arg=="--help" || arg=="-h") {usage(std::cout);return 0;}
            else throw std::runtime_error("unknown option "+std::string(arg));
        }
        if (worker && (c.model.empty() || !c.input.empty() || !c.output.empty()))
            throw std::runtime_error("worker requires --model and per-request input and output_dir");
        if (!worker && (c.model.empty() || c.input.empty() || c.output.empty()))
            throw std::runtime_error("--model, --input and --output-dir are required");
        if (c.pace!="eco" && c.pace!="balanced" && c.pace!="max")
            throw std::runtime_error("--pace requires eco, balanced or max");
        if (c.chunker!="legacy" && c.chunker!="s2")
            throw std::runtime_error("--chunker requires legacy or s2");
        if (c.profile!="compact" && c.profile!="throughput")
            throw std::runtime_error("--profile requires compact or throughput");
        if (!c.source.empty() && !c.source.starts_with("https://") && !c.source.starts_with("http://"))
            throw std::runtime_error("--source-url requires an HTTP(S) URL");
        if (c.ane==flash::AneMode::adaptive) {
            if (!explicit_encoder) c.enc_batch=10;
            if (!c.dec_batch) c.dec_batch=64;
            if (!explicit_requests) c.ane_inflight=2;
        }
        if (worker) flash::transcription_worker(c);
        else flash::transcribe(c);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"pacetranscribe: "<<e.what()<<'\n';
        return 1;
    }
}
