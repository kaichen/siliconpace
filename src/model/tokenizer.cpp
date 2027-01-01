#include "tokenizer.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace flash {
namespace {
struct Range { uint32_t lo, hi; };
constexpr Range nonletters[]{
#include "nonletters.inc"
};
bool is_letter(uint32_t cp) {
    if (cp < 127) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    auto it = std::lower_bound(std::begin(nonletters), std::end(nonletters), cp,
                               [](Range r, uint32_t point) { return r.hi < point; });
    return it == std::end(nonletters) || cp < it->lo;
}
bool is_cj(uint32_t cp) {
    constexpr Range ranges[]{{0x4E00,0x9FFF},{0x3400,0x4DBF},{0x20000,0x2A6DF},
        {0x2A700,0x2CEAF},{0xF900,0xFAFF},{0x2F800,0x2FA1F},{0x3040,0x30FF},
        {0x31F0,0x31FF},{0xFF66,0xFF9F}};
    return std::ranges::any_of(ranges,[&](Range r){return r.lo <= cp && cp <= r.hi;});
}
}
void ScriptCount::add(std::string_view text) {
    for (size_t i = 0; i < text.size();) {
        const uint8_t start = text[i++];
        unsigned tail = 0;
        uint32_t cp = start;
        if (start >= 0x80) {
            if (start >= 0xc2 && start <= 0xdf) { tail=1; cp &= 0x1f; }
            else if (start >= 0xe0 && start <= 0xef) { tail=2; cp &= 0x0f; }
            else if (start >= 0xf0 && start <= 0xf4) { tail=3; cp &= 0x07; }
            else throw std::runtime_error("invalid UTF-8");
            if (tail > text.size()-i) throw std::runtime_error("truncated UTF-8");
            for (unsigned k=0; k<tail; ++k) {
                const uint8_t next = text[i++];
                if ((next & 0xc0) != 0x80) throw std::runtime_error("invalid UTF-8 continuation");
                cp = (cp<<6) | (next & 0x3f);
            }
            if ((tail==2 && cp<0x800) || (tail==3 && cp<0x10000) ||
                (cp>=0xd800 && cp<=0xdfff) || cp>0x10ffff)
                throw std::runtime_error("invalid UTF-8 code point");
        }
        if (is_letter(cp)) { ++letters; cj += is_cj(cp); }
    }
}
bool ScriptCount::no_space(std::string_view language) const {
    return language == "zh" || language == "ja" ||
           ((language.empty() || language == "auto") && cj > letters/2);
}
Tokenizer::Tokenizer(const Gguf& g, uint32_t vocab)
    : pieces_(g.strings("tokenizer.ggml.tokens")),
      languages_(g.strings(g.has("stt.cohere_v2.prompt.languages") ? "stt.cohere_v2.prompt.languages" : "cohere_transcribe_v2.supported_languages")),
      modes_(g.has("stt.cohere_v2.prompt.transcript_styles") ? g.strings("stt.cohere_v2.prompt.transcript_styles") :
             g.has("cohere_transcribe_v2.transcript_modes") ?
            g.strings("cohere_transcribe_v2.transcript_modes") : std::vector<std::string_view>{}),
      template_(g.strings(g.has("stt.cohere_v2.prompt.template") ? "stt.cohere_v2.prompt.template" : "cohere_transcribe_v2.prompt_template")),
      auto_(g.has("cohere_transcribe_v2.auto_language_token") ?
            g.string("cohere_transcribe_v2.auto_language_token") : "<|unklang|>") {
    if (pieces_.size() != vocab || template_.empty()) throw std::runtime_error("invalid tokenizer dimensions");
    for (uint32_t i=0; i<vocab; ++i) ids_.emplace(pieces_[i], i);
}
std::vector<uint32_t> Tokenizer::prompt(std::string_view lang, std::string_view mode) const {
    std::string language_piece(auto_);
    if (!lang.empty() && lang != "auto") {
        if (std::ranges::find(languages_,lang) == languages_.end())
            throw std::runtime_error("unsupported language: " + std::string(lang));
        language_piece = "<|" + std::string(lang) + "|>";
    }
    if (mode.empty()) mode=modes_.empty() ? "verbatim" : modes_.front();
    if (!modes_.empty() && std::ranges::find(modes_,mode)==modes_.end())
        throw std::runtime_error("unsupported transcript mode: " + std::string(mode));
    const std::string mode_piece = "<|" + std::string(mode) + "|>";
    std::vector<uint32_t> ids;
    for (auto piece : template_) {
        if (piece=="<|{language}|>") piece=language_piece;
        else if (piece=="<|{transcript_mode}|>") piece=mode_piece;
        auto found=ids_.find(piece);
        if (found==ids_.end()) throw std::runtime_error("missing prompt piece: " + std::string(piece));
        ids.push_back(found->second);
    }
    return ids;
}
std::string Tokenizer::detok(std::span<const uint32_t> ids) const {
    std::string result;
    for (auto id : ids) {
        if (id >= pieces_.size()) continue;
        auto p = pieces_[id];
        if ((p.size()>=4 && p.starts_with("<|") && p.ends_with("|>")) || p=="<unk>" || p=="<pad>") continue;
        if (p.size()==6 && p.starts_with("<0x") && p.back()=='>') {
            const char bytes[]{p[3],p[4],0};
            result += static_cast<char>(std::strtol(bytes,nullptr,16));
            continue;
        }
        size_t start=0;
        while (true) {
            auto at=p.find("▁",start);
            if (at==p.npos) break;
            result+=p.substr(start,at-start);
            result+=' ';
            start=at+3;
        }
        result+=p.substr(start);
    }
    const auto first=result.find_first_not_of(' ');
    if (first==result.npos) return {};
    return result.substr(first,result.find_last_not_of(' ')-first+1);
}
}
