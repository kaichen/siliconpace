#include "model/tokenizer.hpp"
#include "test.hpp"

using namespace flash;
int main() {
    ScriptCount count;
    count.add("一二。a");
    CHECK(count.no_space("auto") && count.no_space("zh") && !count.no_space("en"));
    count.add("b");
    CHECK(!count.no_space("auto") && count.no_space("ja"));
    bool invalid=false;
    try {count.add("\xf0\x80\x80\x80");} catch (const std::runtime_error&) {invalid=true;}
    CHECK(invalid);
    const auto file=root/"models/cohere-transcribe-2-q8_0.gguf";
    if (!std::filesystem::exists(file)) return 77;
    Gguf g(file);
    Tokenizer t(g,16384);
    CHECK(t.prompt("zh","verbatim")==std::vector<uint32_t>({13764,7,4,5,221,50}));
    CHECK(t.prompt("en","verbatim")==std::vector<uint32_t>({13764,7,4,5,221,62}));
    CHECK(t.prompt("auto","clean")==std::vector<uint32_t>({13764,7,4,5,222,21}));
    const auto tokens=g.strings("tokenizer.ggml.tokens");
    auto id=[&](std::string_view piece){
        for (uint32_t i=0;i<tokens.size();++i) if (tokens[i]==piece) return i;
        throw std::runtime_error("missing token "+std::string(piece));
    };
    const uint32_t ids[]{id("▁"),id("<|pnc|>"),id("<0xE4>"),id("<0xB8>"),id("<0x80>"),id("▁"),99999};
    CHECK(t.detok(ids)=="一");
}
