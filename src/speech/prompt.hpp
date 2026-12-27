#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ming {

class Tokenizer {
public:
    explicit Tokenizer(const std::string &directory);
    // Replace the first vision_pad embedding with zeros before prefill.
    std::vector<int> prompt(const std::string &text, const std::string &voice,
                            const std::string &instruct, const std::string &language) const;

private:
    struct Data;
    std::shared_ptr<const Data> data;
};

std::vector<std::string> splitText(const std::string &text);
std::string chooseVoice(const std::string &text, const std::string &language);
int speechUnits(const std::string &text);
std::pair<std::string, std::string> bisect(const std::string &text);

} // namespace ming
