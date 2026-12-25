#include "ane/package.hpp"
#include "test.hpp"
#include <fcntl.h>
#include <fstream>
#include <sys/file.h>

using namespace flash;
namespace fs=std::filesystem;

int main() {
    Temp cache;
    CHECK(setenv("PACETRANSCRIBE_ANE_CACHE_DIR",cache.dir.c_str(),1)==0);
    RunConfig config;
    config.ane=AneMode::adaptive;
    config.model=cache.dir/"source.gguf";
    const std::string hash(64,'a'),other(64,'b');
    const auto resolve=[&](bool replay=true) {
        return resolve_ane_package(config,hash,WeightType::q8_0,replay);
    };
    // Replay is read-only. It also lets us stage a miniature managed entry
    // without requiring an actual GGUF, accelerator or Python environment.
    const auto miss=resolve();
    CHECK(!miss.ready() && fs::is_empty(cache.dir));
    const auto dir=miss.directory;
    const auto weights=dir/"encoder-m3500.mlmodelc"/"weights"/"weight.bin";
    fs::create_directories(weights.parent_path());
    std::ofstream(weights)<<"test";
    auto manifest=[&](const std::string& key) {
        std::ofstream(dir/"encoder-m3500.json")
            <<R"({"schema_version":1,"layers":48,"width":1280,"mel_bucket":3500,"encoder_bucket":438,)"
            <<R"("stages":6,"weight_encoding":"w8-channel","source_gguf_sha256":")"<<key
            <<R"(","compiled":{"files":[{"path":"weights/weight.bin","bytes":4}]}})";
    };
    manifest(hash);
    CHECK(resolve(false).status=="hit");
    CHECK(resolve_ane_package(config,other,WeightType::q8_0,true).directory!=dir);
    // A valid manifest in another recipe must not satisfy this lookup.
    const auto alternate=cache.dir/"different-recipe"/hash;
    fs::create_directories(alternate.parent_path());
    fs::rename(dir,alternate);
    CHECK(!resolve().ready());
    fs::rename(alternate,dir);
    manifest(other);
    CHECK(!resolve().ready());
    manifest(hash);
    fs::resize_file(weights,2);
    CHECK(!resolve().ready());

    // A second transcription can proceed on Metal while the first prepares
    // a replacement. It must leave the first process's log intact.
    const auto log=dir.string()+".log";
    int fd=open(log.c_str(),O_CREAT|O_RDWR,0600);
    CHECK(fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 && write(fd,"building",8)==8);
    const auto pending=resolve(false);
    CHECK(!pending.ready() && pending.status=="preparing" && fs::file_size(log)==8);
    close(fd);

    // Never announce a background build if we cannot launch the exporter.
    CHECK(setenv("PATH",cache.dir.c_str(),1)==0);
    const auto unavailable=resolve(false);
    CHECK(!unavailable.ready() && unavailable.status=="unavailable" &&
          unavailable.error.find("uv")!=std::string::npos);

    config.ane_model_dir=cache.dir/"explicit";
    const auto manual=resolve(false);
    CHECK(manual.status=="explicit" && manual.directory==config.ane_model_dir && !fs::exists(manual.directory));
    config.ane_model_dir.clear();
    CHECK(!resolve_ane_package(config,other,WeightType::q4_k,false).ready());
}
