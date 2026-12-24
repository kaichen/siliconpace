#include "writers.hpp"
#include <cstdio>
#include <fcntl.h>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace flash {
namespace {
std::ofstream write_file(const std::filesystem::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    stream.open(path,std::ios::binary);
    return stream;
}
std::string timestamp(int64_t seconds) {
    std::ostringstream out;
    out<<std::setfill('0');
    if (seconds>=3600) out<<seconds/3600<<':';
    out<<std::setw(2)<<seconds/60%60<<':'<<std::setw(2)<<seconds%60;
    return out.str();
}
// A malformed byte-fallback token must not prevent transcript publication.
std::string utf8_text(std::string_view raw) {
    std::string text;
    text.reserve(raw.size());
    for (size_t begin=0;begin<raw.size();) {
        const auto lead=uint8_t(raw[begin]);
        const unsigned bytes=lead<0x80 ? 1 : lead>=0xc2 && lead<=0xdf ? 2 :
                             lead>=0xe0 && lead<=0xef ? 3 : lead>=0xf0 && lead<=0xf4 ? 4 : 0;
        size_t end=begin+1;
        while (end<raw.size() && end<begin+bytes) {
            const auto next=uint8_t(raw[end]);
            if (next<0x80 || next>0xbf) break;
            if (end==begin+1 && ((lead==0xe0 && next<0xa0) || (lead==0xed && next>=0xa0) ||
                (lead==0xf0 && next<0x90) || (lead==0xf4 && next>=0x90))) break;
            ++end;
        }
        if (bytes && end==begin+bytes) text.append(raw.substr(begin,bytes));
        else text+="\xef\xbf\xbd";
        begin=end;
    }
    return text;
}
}
std::string json_string(std::string_view value) {
    constexpr char hex[]="0123456789abcdef";
    std::string out="\"";
    for (const unsigned char c:value) {
        if (c=='"' || c=='\\') {out+='\\';out+=char(c);}
        else if (c<32) {
            out+="\\u00";
            out+=hex[c>>4];out+=hex[c&15];
        } else out+=char(c);
    }
    out+='"';
    return out;
}
std::string navigation_link(std::string_view url,int64_t seconds) {
    const auto hash=url.find('#');
    const auto fragment=hash==url.npos ? std::string_view{} : url.substr(hash);
    const auto base=url.substr(0,hash);
    const auto q=base.find('?');
    std::string result(base.substr(0,q));
    result+='?';
    if (q!=base.npos) {
        auto args=base.substr(q+1);
        while (!args.empty()) {
            const auto next=args.find('&');
            const auto pair=args.substr(0,next);
            const auto key=pair.substr(0,pair.find('='));
            if (!pair.empty() && key!="t" && key!="start" && key!="time_continue")
                result+=std::string(pair)+"&";
            if (next==args.npos) break;
            args.remove_prefix(next+1);
        }
    }
    result+="t="+std::to_string(seconds)+"s";
    if (!fragment.starts_with("#t=")) result+=fragment;
    return result;
}
Writers::Writers(const std::filesystem::path& dest,std::string source,bool segments,bool token_trace)
    : dest_(std::filesystem::absolute(dest).lexically_normal()),url_(std::move(source)),segments_(segments) {
    if (dest_.filename().empty()) throw std::runtime_error("output directory needs a name");
    const auto parent=dest_.parent_path();
    std::filesystem::create_directories(parent);
    if (std::filesystem::exists(dest_)) throw std::runtime_error("output directory already exists: "+dest_.string());
    std::string pattern=(parent/("."+dest_.filename().string()+".XXXXXX")).string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create output staging directory");
    stage_=pattern;
    try {
        spool_=write_file(stage_/"chunks.bin");
        if (token_trace) tokens_=write_file(stage_/"token_ids.u32le");
        if (segments_) {
            jsonl_=write_file(stage_/"segments.jsonl");
            reading_=write_file(stage_/"reading.md");
            reading_<<"# Transcript\n\nTimes mark paragraph navigation ranges.\n\n";
        }
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove_all(stage_,ec);
        throw;
    }
}
Writers::~Writers() {
    if (!stage_.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(stage_,ec);
    }
}
void Writers::push(ChunkSpan span,std::string_view raw,std::span<const uint32_t> ids) {
    if (span.start!=end_ || span.end<=span.start) throw std::runtime_error("noncontiguous output span");
    const auto text=utf8_text(raw);
    if (tokens_.is_open() && !ids.empty())
        tokens_.write(reinterpret_cast<const char*>(ids.data()),ids.size_bytes());
    script_.add(text);
    if (!text.empty()) {
        const uint64_t bytes=text.size();
        spool_.write(reinterpret_cast<const char*>(&bytes),sizeof(bytes));
        spool_.write(text.data(),text.size());
    }
    if (segments_) {
        jsonl_<<"{\"schema_version\":1,\"index\":"<<index_
              <<",\"sample_rate_hz\":16000,\"start_sample\":"<<span.start
              <<",\"end_sample\":"<<span.end<<",\"text\":"<<json_string(text)<<"}\n";
        if (!text.empty()) {
            const auto seconds=span.start/16000;
            reading_<<'['<<timestamp(seconds)<<']';
            if (!url_.empty()) reading_<<"(<"<<navigation_link(url_,seconds)<<">)";
            reading_<<' '<<text<<"\n\n";
        }
    }
    ++index_;end_=span.end;
}
void Writers::finish_text(std::string_view language) {
    spool_.close();
    if (tokens_.is_open()) tokens_.close();
    auto transcript=write_file(stage_/"transcript.txt");
    {
        std::ifstream input(stage_/"chunks.bin",std::ios::binary);
        if (!input) throw std::runtime_error("cannot read staged transcript");
        const bool spaces=!script_.no_space(language);
        bool first=true;
        uint64_t size=0;
        while (input.read(reinterpret_cast<char*>(&size),sizeof(size))) {
            std::string chunk(size,'\0');
            if (!input.read(chunk.data(),size)) throw std::runtime_error("incomplete staged transcript chunk");
            if (!first && spaces) transcript<<' ';
            transcript<<chunk;
            first=false;
        }
        if (!input.eof() || input.gcount()!=0) throw std::runtime_error("incomplete staged transcript");
    }
    transcript<<'\n';
    transcript.close();
    std::filesystem::remove(stage_/"chunks.bin");
    if (segments_) {jsonl_.close();reading_.close();}
}
void Writers::publish(std::string_view manifest) {
    auto out=write_file(stage_/"run.json");
    out<<manifest<<'\n';out.close();
    if (renameatx_np(AT_FDCWD,stage_.c_str(),AT_FDCWD,dest_.c_str(),RENAME_EXCL)!=0)
        throw std::runtime_error("cannot publish output directory: "+dest_.string());
    stage_.clear();
}
}
