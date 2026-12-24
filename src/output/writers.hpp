#pragma once
#include "audio/chunker.hpp"
#include "model/tokenizer.hpp"
#include <fstream>

namespace flash {
std::string json_string(std::string_view value);
std::string navigation_link(std::string_view url,int64_t seconds);
class Writers {
public:
    Writers(const std::filesystem::path& destination,std::string source,bool segments,bool token_trace=false);
    ~Writers();
    Writers(const Writers&)=delete;
    Writers& operator=(const Writers&)=delete;
    void push(ChunkSpan span,std::string_view text,std::span<const uint32_t> ids={});
    void finish_text(std::string_view language);
    void publish(std::string_view manifest);
private:
    std::filesystem::path dest_,stage_;
    std::string url_;
    bool segments_;
    std::ofstream spool_,jsonl_,reading_,tokens_;
    ScriptCount script_;
    size_t index_=0;
    int64_t end_=0;
};
}
