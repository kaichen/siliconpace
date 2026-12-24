#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <unistd.h>

namespace flash {
struct AneProfile {
    double service_ms=0,metal_ms_row=0,decode_ms=0,tail_ms=0;
    double encode_duty=0,decode_duty=0,active_watts=0,interference=0;
};

// Optional, local arm64 cache. Concurrent transcriptions publish complete
// snapshots independently. The last successful rename wins.
class AneProfileStore {
public:
    explicit AneProfileStore(std::string_view key,std::filesystem::path dir={}) {
        if (key.empty() || key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-_")!=key.npos) return;
        if (dir.empty()) {
            if (auto override_dir=std::getenv("FLASHASR_ANE_PROFILE_DIR")) dir=override_dir;
            else if (auto home=std::getenv("HOME");home && *home)
                dir=std::filesystem::path(home)/".cache/flashasr/ane";
        }
        if (dir.empty()) return;
        char model[128]{},chip[128]{};
        size_t m=sizeof(model),c=sizeof(chip);
        if (sysctlbyname("hw.model",model,&m,nullptr,0) ||
            sysctlbyname("machdep.cpu.brand_string",chip,&c,nullptr,0)) return;
        path_=dir/(std::string(model)+"-"+chip+"-"+std::string(key)+".profile");
    }

    AneProfile load() const {
        std::error_code ec;
        if (path_.empty() || !std::filesystem::is_regular_file(path_,ec)) return {};
        std::ifstream input(path_,std::ios::binary);
        Record record;
        if (!input.read(reinterpret_cast<char*>(&record),sizeof(record)) || input.peek()!=EOF ||
            record.version!=1 || record.checksum!=checksum(record.values) || !valid(record.values)) return {};
        return record.values;
    }

    void save(const AneProfile& values) const {
        if (path_.empty() || !valid(values)) return;
        std::error_code ec;
        std::filesystem::create_directories(path_.parent_path(),ec);
        if (ec) return;
        auto temp=path_.string()+".XXXXXX";
        const int fd=mkstemp(temp.data());
        if (fd<0) return;
        const Record record{1,values,checksum(values)};
        const auto n=write(fd,&record,sizeof(record));
        if (close(fd) || n!=sizeof(record) || std::rename(temp.c_str(),path_.c_str()))
            unlink(temp.c_str());
    }
private:
    struct Record {
        uint64_t version;
        AneProfile values;
        uint64_t checksum;
    };
    static uint64_t checksum(const AneProfile& values) {
        uint64_t hash=14695981039346656037ULL;
        for (auto b:std::as_bytes(std::span(&values,1)))
            hash=(hash^static_cast<uint64_t>(b))*1099511628211ULL;
        return hash;
    }
    static bool valid(const AneProfile& p) {
        for (double ms:{p.service_ms,p.metal_ms_row,p.decode_ms,p.tail_ms})
            if (!(ms>=0 && ms<=60000)) return false;
        for (double ratio:{p.encode_duty,p.decode_duty,p.interference})
            if (!(ratio>=0 && ratio<=1)) return false;
        return p.active_watts>=0 && p.active_watts<=1000;
    }
    std::filesystem::path path_;
};
}
