#pragma once
#include "gguf.hpp"
#include <string>

namespace flash {
struct ScriptCount {
    uint64_t letters = 0, cj = 0;
    void add(std::string_view text);
    bool no_space(std::string_view language) const;
};
class Tokenizer {
public:
    explicit Tokenizer(const Gguf& gguf, uint32_t vocab);
    std::vector<uint32_t> prompt(std::string_view language, std::string_view mode) const;
    std::string detok(std::span<const uint32_t> ids) const;
private:
    std::vector<std::string_view> pieces_, languages_, modes_, template_;
    std::string_view auto_;
    std::unordered_map<std::string_view, uint32_t> ids_;
};
}
