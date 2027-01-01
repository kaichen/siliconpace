#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#include "pcm.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

struct AudioTrim { uint32_t skip=0, frames=0; }; // 16 kHz frames, zero length means read to EOF
extern "C" int sp_extract_audio(int input,int output,uint32_t max_seconds,AudioTrim* trim);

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

// AudioToolbox receives a seekable byte source with no path or URL as context.
// The temporary track used by unsupported containers is unlinked at creation.
struct LocalFile {
    int fd=-1;
    ~LocalFile() { if (fd>=0) close(fd); }
    static SInt64 size(void* context) {
        struct stat st{};
        if (fstat(static_cast<LocalFile*>(context)->fd,&st)) return 0;
        return st.st_size;
    }
    static OSStatus read(void* context,SInt64 offset,UInt32 n,void* dst,UInt32* count) {
        auto fd=static_cast<LocalFile*>(context)->fd;
        ssize_t got;
        do { got=pread(fd,dst,n,offset); } while (got<0 && errno==EINTR);
        *count=got<0 ? 0 : UInt32(got);
        return got<0 ? OSStatus(kAudioFileUnspecifiedError) : 0;
    }
    AudioTrim extract(uint32_t max_seconds) {
        std::string path=(std::filesystem::temp_directory_path()/"pace-track-XXXXXX").string();
        LocalFile track{mkstemp(path.data())};
        if (track.fd<0 || unlink(path.c_str())!=0) throw std::runtime_error("cannot create temporary audio track");
        LocalFile src{dup(fd)}, dst{dup(track.fd)};
        if (src.fd<0 || dst.fd<0) throw std::runtime_error("cannot duplicate file handles");
        AudioTrim trim;
        const auto status=sp_extract_audio(src.fd,dst.fd,max_seconds,&trim);
        src.fd=dst.fd=-1; // ownership transferred
        if (status) throw std::runtime_error("unsupported or incomplete audio track");
        std::swap(fd,track.fd);
        return trim;
    }
};
}

struct PcmReader::Impl {
    std::ifstream file;
    uint64_t remaining=0;
    LocalFile source;
    AudioFileID audio=nullptr;
    ExtAudioFileRef ext=nullptr;
    AVAssetReader* reader=nil;
    AVAssetReaderTrackOutput* track=nil;
    AudioChannelLayout codedLayout{};
    std::vector<int16_t> packet;
    size_t position=0;
    uint32_t skip=0;
    uint64_t converted_frames=UINT64_MAX;
    const char* decoder="pcm16";
    ~Impl() {
        if (ext) ExtAudioFileDispose(ext);
        if (audio) AudioFileClose(audio);
        if (reader.status==AVAssetReaderStatusReading) [reader cancelReading];
    }
    // Some encoders store the gapless delay and padding in a Xing/Info tag
    // that Core Audio skips without constructing a packet table. Honor a
    // complete, matching tag only when the native decoder hasn't trimmed it.
    void trimMP3() {
        AudioStreamBasicDescription format{};
        UInt32 len=sizeof(format);
        if (ExtAudioFileGetProperty(ext,kExtAudioFileProperty_FileDataFormat,&len,&format) ||
            format.mFormatID!=kAudioFormatMPEGLayer3 || format.mSampleRate<8000) return;
        AudioFilePacketTableInfo table{};
        len=sizeof(table);
        if (!AudioFileGetProperty(audio,kAudioFilePropertyPacketTableInfo,&len,&table)) return;
        SInt64 offset=0, frames=0;
        len=sizeof(offset);
        if (AudioFileGetProperty(audio,kAudioFilePropertyDataOffset,&len,&offset) || offset<32 ||
            ExtAudioFileGetProperty(ext,kExtAudioFileProperty_FileLengthFrames,&len,&frames) || frames<=0) return;
        std::array<uint8_t,2048> header{};
        const auto size=std::min<size_t>(header.size(),size_t(offset));
        if (pread(source.fd,header.data(),size,offset-size)!=ssize_t(size)) return;
        auto be32=[](const uint8_t* p) {
            return uint32_t(p[0])<<24 | uint32_t(p[1])<<16 | uint32_t(p[2])<<8 | uint32_t(p[3]);
        };
        for (size_t i=0;i+36<=size;++i) {
            const auto* tag=header.data()+i;
            if (memcmp(tag,"Xing",4) && memcmp(tag,"Info",4)) continue;
            const auto flags=be32(tag+4);
            if (!(flags&1) || flags>15 || uint64_t(be32(tag+8))*format.mFramesPerPacket!=uint64_t(frames)) continue;
            const size_t start=i+12+((flags&2)?4:0)+((flags&4)?100:0)+((flags&8)?4:0);
            if (start+24>size) continue;
            const auto* name=header.data()+start;
            if (memcmp(name,"Lavc",4) && memcmp(name,"Lavf",4) && memcmp(name,"LAME",4)) continue;
            const auto delay=uint32_t(name[21])<<4 | (name[22]>>4);
            const auto pad=uint32_t(name[22]&15)<<8 | name[23];
            if (delay+pad>=frames) return;
            const double ratio=16000.0/format.mSampleRate;
            skip=uint32_t(std::llround(delay*ratio));
            converted_frames=uint64_t(std::llround((frames-delay-pad)*ratio));
            return;
        }
    }
    // Some compressed formats silently drop a channel (or all audio) when
    // AudioConverter also performs a custom mix. Decode all channels at
    // 16 kHz first, then fold them once using the source speaker layout.
    UInt32 channels=1;
    std::array<Float32,32> weights{};
    std::vector<Float32> interleaved;

    struct Layout {
        AudioChannelLayout base;
        AudioChannelDescription extra[31];
    };
    void prepareMix(UInt32 n,const AudioChannelLayout* layout) {
        if (!n || n>weights.size()) throw std::runtime_error("unsupported channel count");
        channels=n;
        if (n==1) { weights[0]=1; return; }
        // A declared layout may be a tag, a speaker bitmap or explicit labels.
        Layout expanded{};
        bool known=layout;
        if (known && layout->mChannelLayoutTag!=kAudioChannelLayoutTag_UseChannelDescriptions) {
            const bool bitmap=layout->mChannelLayoutTag==kAudioChannelLayoutTag_UseChannelBitmap;
            const UInt32 spec=bitmap ? layout->mChannelBitmap : layout->mChannelLayoutTag;
            UInt32 len=sizeof(expanded);
            layout=&expanded.base;
            known=!AudioFormatGetProperty(bitmap ? kAudioFormatProperty_ChannelLayoutForBitmap :
                kAudioFormatProperty_ChannelLayoutForTag,sizeof(spec),&spec,&len,&expanded.base);
        }
        known=known && layout->mNumberChannelDescriptions==n;
        Float32 total=0;
        for (UInt32 i=0;i<n;++i) {
            auto label=known ? layout->mChannelDescriptions[i].mChannelLabel : kAudioChannelLabel_Unknown;
            if (!known && (n==6 || n==8)) {
                constexpr AudioChannelLabel order[]={kAudioChannelLabel_Left,kAudioChannelLabel_Right,
                    kAudioChannelLabel_Center,kAudioChannelLabel_LFEScreen};
                label=i<4 ? order[i] : kAudioChannelLabel_LeftSurround;
            }
            switch (label) {
                case kAudioChannelLabel_Center: weights[i]=1.41421356f; break;
                case kAudioChannelLabel_LFEScreen: case kAudioChannelLabel_LFE2: weights[i]=0; break;
                case kAudioChannelLabel_LeftSurround: case kAudioChannelLabel_RightSurround:
                case kAudioChannelLabel_LeftSurroundDirect: case kAudioChannelLabel_RightSurroundDirect:
                case kAudioChannelLabel_RearSurroundLeft: case kAudioChannelLabel_RearSurroundRight:
                    weights[i]=0.70710678f; break;
                default: weights[i]=1; break;
            }
            total+=weights[i];
        }
        if (!total) throw std::runtime_error("no speech channels");
        for (auto& w:weights) w/=total;
    }
    void mix(int16_t* output,size_t n) const {
        auto* sample=interleaved.data();
        for (size_t i=0;i<n;++i) {
            Float32 sum=0;
            for (UInt32 ch=0;ch<channels;++ch) sum+=*sample++ * weights[ch];
            output[i]=int16_t(std::lrintf(std::clamp(sum*32768.f,-32768.f,32767.f)));
        }
    }
    UInt32 readAudio(int16_t* output,UInt32 n) {
        const bool mono=channels==1;
        AudioBufferList dst{1,{{channels,n*channels*(mono ? 2u : 4u),
            mono ? static_cast<void*>(output) : static_cast<void*>(interleaved.data())}}};
        if (ExtAudioFileRead(ext,&n,&dst)) throw std::runtime_error("audio conversion failed");
        if (!mono) mix(output,n);
        return n;
    }
    bool openAudio() {
        if (AudioFileOpenWithCallbacks(&source,LocalFile::read,nullptr,LocalFile::size,nullptr,0,&audio)) return false;
        if (ExtAudioFileWrapAudioFileID(audio,false,&ext)) return false;
        AudioStreamBasicDescription input{};
        UInt32 len=sizeof(input);
        if (ExtAudioFileGetProperty(ext,kExtAudioFileProperty_FileDataFormat,&len,&input))
            throw std::runtime_error("missing source format");
        Layout raw{};
        len=sizeof(raw);
        const bool known=input.mChannelsPerFrame>1 &&
            !ExtAudioFileGetProperty(ext,kExtAudioFileProperty_FileChannelLayout,&len,&raw.base);
        prepareMix(input.mChannelsPerFrame,known ? &raw.base : nullptr);
        AudioStreamBasicDescription out{16000,kAudioFormatLinearPCM,
            kAudioFormatFlagIsSignedInteger|kAudioFormatFlagIsPacked,2,1,2,1,16,0};
        if (channels>1) {
            interleaved.resize(16384*channels);
            out.mFormatFlags=kAudioFormatFlagIsFloat|kAudioFormatFlagIsPacked;
            out.mBytesPerPacket=out.mBytesPerFrame=channels*4;
            out.mChannelsPerFrame=channels;
            out.mBitsPerChannel=32;
        }
        if (ExtAudioFileSetProperty(ext,kExtAudioFileProperty_ClientDataFormat,sizeof(out),&out)) {
            ExtAudioFileDispose(ext);
            ext=nullptr;
            return false;
        }
        trimMP3();
        return true;
    }
    void openMovie(const std::filesystem::path& input,NSString* mime) {
        @autoreleasepool {
            NSURL* url=[NSURL fileURLWithFileSystemRepresentation:input.c_str() isDirectory:NO relativeToURL:nil];
            NSDictionary* options=@{AVURLAssetReferenceRestrictionsKey:@(AVAssetReferenceRestrictionForbidAll),
                                    AVURLAssetOverrideMIMETypeKey:mime};
            AVURLAsset* asset=[AVURLAsset URLAssetWithURL:url options:options];
            // This dedicated decoding thread owns the synchronous reader.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            AVAssetTrack* first=[asset tracksWithMediaType:AVMediaTypeAudio].firstObject;
            if (!first) throw std::runtime_error("no local audio track");
            // A MOV speaker bitmap says which speakers exist, but AAC can
            // store them in a different order. Ask the codec for that order.
            auto desc=(__bridge CMAudioFormatDescriptionRef)first.formatDescriptions.firstObject;
            size_t size=0;
            auto cookie=desc ? CMAudioFormatDescriptionGetMagicCookie(desc,&size) : nullptr;
            UInt32 length=sizeof(codedLayout);
            if (cookie && size<=UINT32_MAX && AudioFormatGetProperty(kAudioFormatProperty_ChannelLayoutFromESDS,
                    UInt32(size),cookie,&length,&codedLayout)) codedLayout={};
            reader=[[AVAssetReader alloc] initWithAsset:asset error:nil];
            NSDictionary* pcm=@{AVFormatIDKey:@(kAudioFormatLinearPCM),AVSampleRateKey:@16000,
                AVLinearPCMBitDepthKey:@32,AVLinearPCMIsFloatKey:@YES,
                AVLinearPCMIsBigEndianKey:@NO,AVLinearPCMIsNonInterleaved:@NO};
            track=[AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:first outputSettings:pcm];
            track.alwaysCopiesSampleData=NO;
            if (![reader canAddOutput:track]) throw std::runtime_error("unsupported media track");
            [reader addOutput:track];
            if (![reader startReading]) throw std::runtime_error("cannot open local media");
#pragma clang diagnostic pop
            decoder="AVFoundation";
        }
    }
    bool nextPacket() {
        @autoreleasepool {
            if (reader.status==AVAssetReaderStatusCompleted) return false;
            std::unique_ptr<std::remove_pointer_t<CMSampleBufferRef>,decltype(&CFRelease)>
                sample([track copyNextSampleBuffer],CFRelease);
            if (!sample) {
                if (reader.status!=AVAssetReaderStatusCompleted) throw std::runtime_error("media decode failed");
                return false;
            }
            auto desc=CMSampleBufferGetFormatDescription(sample.get());
            auto format=desc ? CMAudioFormatDescriptionGetStreamBasicDescription(desc) : nullptr;
            if (!format || format->mSampleRate!=16000 || format->mBitsPerChannel!=32 ||
                !(format->mFormatFlags&kAudioFormatFlagIsFloat))
                throw std::runtime_error("invalid movie audio format");
            if (packet.empty() || channels!=format->mChannelsPerFrame) {
                auto layout=CMAudioFormatDescriptionGetChannelLayout(desc,nullptr);
                if ((!layout || layout->mChannelLayoutTag==kAudioChannelLayoutTag_UseChannelBitmap) &&
                    AudioChannelLayoutTag_GetNumberOfChannels(codedLayout.mChannelLayoutTag)==format->mChannelsPerFrame)
                    layout=&codedLayout;
                prepareMix(format->mChannelsPerFrame,layout);
            }
            auto block=CMSampleBufferGetDataBuffer(sample.get());
            const size_t bytes=block ? CMBlockBufferGetDataLength(block) : 0;
            if (!bytes || bytes%(channels*sizeof(Float32))) throw std::runtime_error("invalid PCM packet");
            interleaved.resize(bytes/sizeof(Float32));
            if (CMBlockBufferCopyDataBytes(block,0,bytes,interleaved.data()))
                throw std::runtime_error("cannot read PCM packet");
            packet.resize(interleaved.size()/channels);
            mix(packet.data(),packet.size());
            position=0;
            return true;
        }
    }
};

PcmReader::PcmReader(const std::filesystem::path& input,bool pcm_only,uint32_t max_seconds) :
    impl_(std::make_unique<Impl>()) {
    auto& p=*impl_;
    if (!std::filesystem::is_regular_file(input)) throw std::runtime_error("expected a local media file");
    p.file.open(input,std::ios::binary);
    if (!p.file) throw std::runtime_error("cannot read local audio: "+input.string());
    const auto wav=inspect(p.file,std::filesystem::file_size(input));
    if (wav.offset) {
        p.file.clear();
        p.file.seekg(wav.offset);
        p.remaining=wav.bytes;
        return;
    }
    if (pcm_only) throw std::runtime_error("expected 16 kHz mono PCM16 WAV");
    p.file.close();
    p.source.fd=open(input.c_str(),O_RDONLY|O_CLOEXEC);
    std::array<char,384> prefix{};
    if (p.source.fd<0 || pread(p.source.fd,prefix.data(),prefix.size(),0)<12) throw std::runtime_error("bad audio header");
    const std::string_view head(prefix.data(),prefix.size());
    const bool oggFlac=head.starts_with("OggS") &&
        head.substr(27+uint8_t(prefix[26]),5)=="\x7f" "FLAC";
    const bool container=oggFlac || head.starts_with("\x1a\x45\xdf\xa3") || head.starts_with("\x30\x26\xb2\x75") ||
                         (head.starts_with("RIFF") && head.substr(8,4)=="AVI ");
    const auto trim=container ? p.source.extract(max_seconds) : AudioTrim{};
    if (p.openAudio()) {
        if (p.converted_frames==UINT64_MAX) {
            p.skip=trim.skip;
            if (trim.frames) p.converted_frames=trim.frames;
        }
        p.decoder=container ? "PaceContainers+AudioToolbox" : "AudioToolbox";
        return;
    }
    // Only positively identified movie containers enter AVURLAsset. Never
    // hand an arbitrary upload, playlist or client filename to a URL loader.
    if (little32(prefix.data())==0xba010000) p.openMovie(input,@"video/mpeg");
    else if (prefix[0]==0x47 && prefix[188]==0x47) p.openMovie(input,@"video/mp2t");
    else if (head.substr(4,4)=="ftyp" || head.substr(4,4)=="moov" || head.substr(4,4)=="mdat")
        p.openMovie(input,head.substr(8,4)=="qt  " ? @"video/quicktime" : @"video/mp4");
    else throw std::runtime_error("unknown or unsupported local audio");
}

PcmReader::~PcmReader() = default;
std::string_view PcmReader::decoder() const {return impl_->decoder;}

bool PcmReader::has_more_than(uint64_t samples) const {
    return impl_->file.is_open() && impl_->remaining/2>samples;
}

size_t PcmReader::read(std::span<int16_t> output) {
    auto& p=*impl_;
    if (p.file.is_open()) {
        const auto n=std::min<uint64_t>(output.size_bytes(),p.remaining);
        if (n && !p.file.read(reinterpret_cast<char*>(output.data()),n)) throw std::runtime_error("truncated PCM WAV");
        p.remaining-=n;
        return n/2;
    }
    size_t got=0;
    while (got<output.size()) {
        if (p.ext) {
            UInt32 n=UInt32(std::min<uint64_t>({output.size()-got,16384,p.converted_frames}));
            if (!n) break;
            n=p.readAudio(output.data()+got,n);
            if (!n) break;
            if (p.skip) {
                const auto discard=std::min(n,p.skip);
                n-=discard;
                p.skip-=discard;
                std::memmove(output.data()+got,output.data()+got+discard,n*2);
            }
            p.converted_frames-=n;
            got+=n;
        } else {
            if (p.position==p.packet.size() && !p.nextPacket()) break;
            const auto n=std::min(output.size()-got,p.packet.size()-p.position);
            std::copy_n(p.packet.data()+p.position,n,output.data()+got);
            got+=n;
            p.position+=n;
        }
    }
    return got;
}

// Keep untrusted compressed input outside of both the HTTP process and the
// resident model. The service owns the output file and cancels this process.
int decode_upload(const std::filesystem::path& input) {
    constexpr uint32_t limit=7200, rate=16000;
    PcmReader pcm(input,false,limit+1);
    std::array<int16_t,16384> samples;
    uint32_t frames=0;
    while (auto n=pcm.read(samples)) {
        if (frames+n>limit*rate) return 3;
        if (fwrite(samples.data(),sizeof(int16_t),n,stdout)!=n) throw std::runtime_error("cannot write decoded audio");
        frames+=n;
    }
    if (!frames || fflush(stdout)!=0) throw std::runtime_error("empty or incomplete audio");
    return 0;
}
}
