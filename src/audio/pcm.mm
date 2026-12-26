#include "pcm.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <signal.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;

namespace flash {
namespace {
uint32_t little32(const char* p) {
    const auto* b=reinterpret_cast<const uint8_t*>(p);
    return uint32_t(b[0]) | uint32_t(b[1])<<8 | uint32_t(b[2])<<16 | uint32_t(b[3])<<24;
}
uint32_t little16(const char* p) {
    const auto* b=reinterpret_cast<const uint8_t*>(p);
    return uint32_t(b[0]) | uint32_t(b[1])<<8;
}
struct Wav { uint64_t offset=0, bytes=0; };
Wav inspect(std::ifstream& file, uint64_t size) {
    std::array<char,12> header{};
    if (!file.read(header.data(),12) || std::string_view(header.data(),4)!="RIFF" ||
        std::string_view(header.data()+8,4)!="WAVE") return {};
    const uint64_t extent=8+uint64_t(little32(header.data()+4));
    if (extent > size || extent < 12) throw std::runtime_error("truncated RIFF WAV");
    bool compatible=false;
    Wav data;
    for (uint64_t pos=12; pos+8<=extent;) {
        file.seekg(pos);
        if (!file.read(header.data(),8)) throw std::runtime_error("truncated WAV chunk header");
        const auto length=little32(header.data()+4);
        const auto tag=std::string_view(header.data(),4);
        pos+=8;
        if (length>extent-pos) throw std::runtime_error("WAV chunk exceeds RIFF");
        if (tag=="fmt ") {
            std::array<char,16> fmt{};
            if (length<16 || !file.read(fmt.data(),16)) throw std::runtime_error("invalid WAV format");
            compatible=little16(fmt.data())==1 && little16(fmt.data()+2)==1 &&
                       little32(fmt.data()+4)==16000 && little16(fmt.data()+12)==2 &&
                       little16(fmt.data()+14)==16;
        } else if (tag=="data" && !data.offset) {
            data={pos,length};
        }
        pos+=uint64_t(length)+(length&1);
        if (data.offset && compatible) break;
    }
    if (compatible && data.offset && data.bytes%2) throw std::runtime_error("odd PCM16 data size");
    return compatible ? data : Wav{};
}
}
struct PcmReader::Impl {
    std::ifstream file;
    uint64_t remaining=0;
    int fd=-1;
    pid_t pid=-1;
    bool converted=false;
    ~Impl() {
        if (fd>=0) close(fd);
        if (pid>0) {
            kill(pid,SIGTERM);
            while (waitpid(pid,nullptr,0)<0 && errno==EINTR) {}
        }
    }
    void finish() {
        close(fd);
        fd=-1;
        int status=0;
        pid_t waited;
        do { waited=waitpid(pid,&status,0); } while (waited<0 && errno==EINTR);
        pid=-1;
        if (waited<0 || !WIFEXITED(status) || WEXITSTATUS(status)!=0)
            throw std::runtime_error("FFmpeg decode failed");
    }
};
PcmReader::PcmReader(const std::filesystem::path& input,bool pcm_only) : impl_(std::make_unique<Impl>()) {
    auto& p=*impl_;
    p.file.open(input,std::ios::binary);
    if (!p.file || !std::filesystem::is_regular_file(input))
        throw std::runtime_error("cannot read local audio: "+input.string());
    const auto wav=inspect(p.file,std::filesystem::file_size(input));
    if (wav.offset) {
        p.file.clear();
        p.file.seekg(wav.offset);
        p.remaining=wav.bytes;
        return;
    }
    if (pcm_only) throw std::runtime_error("expected 16 kHz mono PCM16 WAV");
    p.file.close();
    int pipe_fd[2];
    if (pipe(pipe_fd)!=0) throw std::runtime_error("FFmpeg pipe creation failed");
    posix_spawn_file_actions_t actions;
    int err=posix_spawn_file_actions_init(&actions);
    if (!err) {
        err=posix_spawn_file_actions_addclose(&actions,pipe_fd[0]);
        if (!err) err=posix_spawn_file_actions_adddup2(&actions,pipe_fd[1],STDOUT_FILENO);
        if (!err && pipe_fd[1]!=STDOUT_FILENO) err=posix_spawn_file_actions_addclose(&actions,pipe_fd[1]);
        std::array<std::string,18> args={"ffmpeg","-nostdin","-v","error","-i",std::filesystem::absolute(input).string(),
            "-map","0:a:0","-vn","-ac","1","-ar","16000","-c:a","pcm_s16le","-f","s16le","pipe:1"};
        std::array<char*,19> argv{};
        for (size_t i=0;i<args.size();++i) argv[i]=args[i].data();
        if (!err) err=posix_spawnp(&p.pid,"ffmpeg",&actions,nullptr,argv.data(),environ);
        posix_spawn_file_actions_destroy(&actions);
    }
    close(pipe_fd[1]);
    if (err) {
        close(pipe_fd[0]);
        throw std::runtime_error("cannot start FFmpeg: "+std::to_string(err));
    }
    p.fd=pipe_fd[0];
    p.converted=true;
}
PcmReader::~PcmReader() = default;
bool PcmReader::uses_ffmpeg() const {return impl_->converted;}
std::string PcmReader::ffmpeg_version() const {
    if (!uses_ffmpeg()) return {};
    FILE* version=popen("ffmpeg -version","r");
    if (!version) return {};
    std::array<char,512> first{};
    if (!fgets(first.data(),int(first.size()),version)) first[0]=0;
    std::array<char,512> discard{};
    while (fread(discard.data(),1,discard.size(),version)) {}
    pclose(version);
    std::string result(first.data());
    if (!result.empty() && result.back()=='\n') result.pop_back();
    return result;
}
size_t PcmReader::read(std::span<int16_t> output) {
    auto& p=*impl_;
    auto* dst=reinterpret_cast<char*>(output.data());
    const auto requested=output.size_bytes();
    if (!p.converted) {
        const auto n=std::min<uint64_t>(requested,p.remaining);
        if (n && !p.file.read(dst,n)) throw std::runtime_error("truncated PCM WAV");
        p.remaining-=n;
        return n/2;
    }
    size_t got=0;
    while (got<requested && p.fd>=0) {
        const auto n=::read(p.fd,dst+got,requested-got);
        if (n<0 && errno==EINTR) continue;
        if (n<0) throw std::runtime_error("FFmpeg PCM read failed");
        if (!n) {p.finish();break;}
        got+=n;
    }
    if (got%2) throw std::runtime_error("FFmpeg produced incomplete PCM16 sample");
    return got/2;
}
}
