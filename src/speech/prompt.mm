#include "prompt.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace ming {
namespace {
using std::string;
using Strings = std::vector<string>;

NSString *ns(const string &value) {
    NSString *result = [[NSString alloc] initWithBytes:value.data() length:value.size()
                                             encoding:NSUTF8StringEncoding];
    if (!result) throw std::invalid_argument("Invalid UTF-8 text");
    return result;
}

string utf8(NSString *value) {
    return string(value.UTF8String, [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
}

NSRegularExpression *regex(NSString *pattern) {
    auto *result = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:nil];
    if (!result) throw std::runtime_error("Invalid Ming tokenizer pattern");
    return result;
}

NSUInteger count(NSRegularExpression *pattern, NSString *value) {
    return [pattern numberOfMatchesInString:value options:0 range:NSMakeRange(0, value.length)];
}

NSString *strip(NSString *text) {
    static auto *spaces = [NSCharacterSet characterSetWithCharactersInString:
        @" \t\n\r\v\f\x1c\x1d\x1e\x1f\u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"];
    return [text stringByTrimmingCharactersInSet:spaces];
}

NSArray<NSString *> *matches(NSRegularExpression *pattern, NSString *value) {
    auto *out = [NSMutableArray<NSString *> array];
    for (NSTextCheckingResult *m in [pattern matchesInString:value options:0 range:NSMakeRange(0, value.length)]) {
        if (m.range.length) [out addObject:[value substringWithRange:m.range]];
    }
    return out;
}

constexpr NSUInteger maxUnits = 24;

NSUInteger semanticLength(NSString *value) {
    static auto *units = regex(@"[一-龥]|[a-zA-Z]+");
    return count(units, value);
}

NSArray<NSString *> *pack(NSArray<NSString *> *pieces) {
    auto *result = [NSMutableArray<NSString *> array];
    auto *current = [NSMutableString string];
    for (NSString *piece in pieces) {
        if (current.length && semanticLength([current stringByAppendingString:piece]) > maxUnits) {
            [result addObject:current];
            current = [NSMutableString string];
        }
        [current appendString:piece];
    }
    if (current.length) [result addObject:current];
    return result;
}

NSArray<NSString *> *fragments(NSString *text) {
    static auto *space = regex(@"[\\s\\x1c-\\x1f]+");
    static auto *chinese = regex(@"[一-鿿]");
    static auto *alnum = regex(@"[\\p{L}\\p{N}]\\z");
    static auto *trailing = regex(@"[,，、;；]\\z");
    text = [space stringByReplacingMatchesInString:strip(text) options:0
                                           range:NSMakeRange(0, strip(text).length) withTemplate:@" "];
    if (!text.length) throw std::invalid_argument("Text must not be empty");
    NSString *period = count(chinese, text) ? @"。" : @".";
    if (count(trailing, text))
        text = [[text substringToIndex:text.length - 1] stringByAppendingString:period];
    else if (count(alnum, text))
        text = [text stringByAppendingString:period];
    if (semanticLength(text) <= maxUnits) return @[text];

    static auto *sentence = regex(@".*?(?:[。！？]|[.!?](?= )|$) *");
    static auto *clause = regex(@".*?(?:[，；、]|[,;](?= )|$) *");
    static auto *word = regex(@"\\[[^\\]]*\\]|[一-龥]|[^ 一-龥]+| +");
    auto *pieces = [NSMutableArray<NSString *> array];
    for (NSString *s in matches(sentence, text)) {
        if (semanticLength(s) <= maxUnits) {
            [pieces addObject:s];
            continue;
        }
        for (NSString *part in matches(clause, s)) {
            if (semanticLength(part) > maxUnits)
                [pieces addObjectsFromArray:pack(matches(word, part))];
            else
                [pieces addObject:part];
        }
    }
    return pack(pieces);
}

void splitKana(NSString *part, Strings &out) {
    static auto *kana = regex(@"[ぁ-ヿ가-힣]");
    if (count(kana, part) > maxUnits) {
        auto [left, right] = bisect(utf8(part));
        splitKana(ns(left), out);
        splitKana(ns(right), out);
    } else if (part.length) {
        out.push_back(utf8(part));
    }
}

string caption(const string &voice) {
    static auto *name = regex(@"\\A[一-鿿]+(?:_[一-鿿]+)*(?: \\([一-鿿]+\\))?\\z");
    if (voice != "US_Emma" && voice != "UK_George" && voice != "UK_Charlotte" && !count(name, ns(voice)))
        throw std::invalid_argument("Invalid Ming voice name: " + voice);
    // The checkpoint expects this field order and json.dumps spacing even for English voices.
    return R"({"audio_sequence": [{"序号": 1, "说话人": "speaker_1", "方言": null, "风格": null, "语速": null, "基频": null, "音量": null, "情感": null, "BGM": {"Genre": null, "Mood": null, "Instrument": null, "Theme": null, "ENV": null, "SNR": null}, "IP": ")" + voice + R"("}]})";
}

uint64_t key(int a, int b) {
    return (uint64_t(a) << 32) | uint32_t(b);
}
} // namespace

Strings splitText(const string &text) {
    @autoreleasepool {
        Strings out;
        for (NSString *part in fragments(ns(text))) splitKana(strip(part), out);
        return out;
    }
}

string chooseVoice(const string &text, const string &language) {
    static auto *chinese = regex(@"[㐀-鿿]");
    return language == "zh" || ((language.empty() || language == "auto") && count(chinese, ns(text)))
        ? "灵小柔" : "US_Emma";
}

int speechUnits(const string &text) {
    static auto *units = regex(@"\\[[^\\]]+\\]|[a-zA-ZÀ-ÿ]+|[\\p{L}\\p{N}_]");
    return std::max(1, int(count(units, ns(text))));
}

std::pair<string, string> bisect(const string &text) {
    static auto *units = regex(@"\\[[^\\]]+\\]|[a-zA-Z]+|\\d+(?:[.,]\\d+)*|[^\\n]");
    auto *parts = matches(units, ns(text));
    if (parts.count < 2) throw std::runtime_error("Ming exhausted its context without a stop token");
    NSUInteger mid = parts.count / 2;
    auto join = [&](NSUInteger start, NSUInteger length) {
        return utf8(strip([[parts subarrayWithRange:NSMakeRange(start, length)] componentsJoinedByString:@""]));
    };
    return {join(0, mid), join(mid, parts.count - mid)};
}

struct Tokenizer::Data {
    NSRegularExpression *pretoken, *added;
    std::unordered_map<string, int> special;
    std::array<int, 256> bytes;
    std::unordered_map<uint64_t, int> merges;

    explicit Data(const string &directory) {
        @autoreleasepool {
            NSData *file = [NSData dataWithContentsOfFile:ns(directory + "/tokenizer.json")];
            NSDictionary *json = file ? [NSJSONSerialization JSONObjectWithData:file options:0 error:nil] : nil;
            NSDictionary *vocab = json[@"model"][@"vocab"];
            NSArray *pairs = json[@"model"][@"merges"];
            if (!vocab || !pairs.count || ![json[@"added_tokens"] count])
                throw std::runtime_error("Missing or invalid Ming tokenizer.json");
            pretoken = regex(json[@"pre_tokenizer"][@"pretokenizers"][0][@"pattern"][@"Regex"]);
            auto *patterns = [NSMutableArray array];
            for (NSDictionary *item in json[@"added_tokens"]) {
                NSString *token = item[@"content"];
                special.emplace(utf8(token), [item[@"id"] intValue]);
                [patterns addObject:[NSRegularExpression escapedPatternForString:token]];
            }
            added = regex([patterns componentsJoinedByString:@"|"]);

            // Qwen ByteLevel maps bytes outside these printable ranges to U+0100 onward.
            unichar next = 256;
            for (int i = 0; i < 256; ++i) {
                unichar c = ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174) ? i : next++;
                NSNumber *token = vocab[[NSString stringWithCharacters:&c length:1]];
                if (!token) throw std::runtime_error("Incomplete Ming byte vocabulary");
                bytes[i] = token.intValue;
            }
            merges.reserve(pairs.count);
            for (NSArray<NSString *> *pair in pairs) {
                int a = [vocab[pair[0]] intValue], b = [vocab[pair[1]] intValue];
                // For Ming Qwen2, merge rank r always produces token 256 + r.
                int token = int(merges.size()) + 256;
                if ([vocab[[pair[0] stringByAppendingString:pair[1]]] intValue] != token)
                    throw std::runtime_error("Unexpected Ming BPE token order");
                merges.emplace(key(a, b), token);
            }
        }
    }

    void bpe(const string &piece, std::vector<int> &ids) const {
        // Merge the lowest ranked adjacent pair, breaking ties by leftmost position.
        std::vector<int> tokens, prev, next;
        using Candidate = std::pair<int, int>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const int n = int(piece.size());
        auto offer = [&](int i) {
            if (i < 0 || next[i] == n) return;
            auto it = merges.find(key(tokens[i], tokens[next[i]]));
            if (it != merges.end()) queue.emplace(it->second, i);
        };
        for (int i = 0; i < n; ++i) {
            tokens.push_back(bytes[(unsigned char)piece[i]]);
            prev.push_back(i - 1);
            next.push_back(i + 1);
            offer(i - 1);
        }
        while (!queue.empty()) {
            auto [token, i] = queue.top();
            queue.pop();
            int j = next[i];
            if (tokens[i] < 0 || j == n) continue;
            auto it = merges.find(key(tokens[i], tokens[j]));
            if (it == merges.end() || it->second != token) continue;
            tokens[i] = token;
            tokens[j] = -1;
            next[i] = next[j];
            if (next[i] != n) prev[next[i]] = i;
            offer(prev[i]);
            offer(i);
        }
        for (int i = 0; i < n; i = next[i]) ids.push_back(tokens[i]);
    }

    void encode(const string &value, std::vector<int> &ids) const {
        NSString *text = ns(value);
        auto ordinary = [&](NSRange range) {
            if (!range.length) return;
            NSString *normalized = [[text substringWithRange:range] precomposedStringWithCanonicalMapping];
            for (NSString *piece in matches(pretoken, normalized)) bpe(utf8(piece), ids);
        };
        NSUInteger start = 0;
        for (NSTextCheckingResult *m in [added matchesInString:text options:0 range:NSMakeRange(0, text.length)]) {
            ordinary(NSMakeRange(start, m.range.location - start));
            ids.push_back(special.at(utf8([text substringWithRange:m.range])));
            start = NSMaxRange(m.range);
        }
        ordinary(NSMakeRange(start, text.length - start));
    }
};

Tokenizer::Tokenizer(const string &directory) : data(std::make_shared<Data>(directory)) {}

std::vector<int> Tokenizer::prompt(const string &text, const string &voice,
                                   const string &instruct, const string &language) const {
    @autoreleasepool {
        static const std::unordered_map<string, string> languages = {
            {"zh", "Chinese"}, {"en", "English"}, {"ja", "Japanese"}, {"ko", "Korean"},
            {"de", "German"}, {"fr", "French"}, {"es", "Spanish"}};
        string description = "Please generate speech based on the following description.\n";
        if (!language.empty() && language != "auto") {
            auto it = languages.find(language);
            if (it == languages.end()) throw std::invalid_argument("Unsupported Ming language: " + language);
            description += "Target language: " + it->second + ".\n";
        }
        if (!voice.empty() && !instruct.empty())
            throw std::invalid_argument("Choose either a built-in voice or a freeform instruction");
        string instruction = instruct.empty() ? caption(voice.empty() ? chooseVoice(text, language) : voice)
                                              : utf8(strip(ns(instruct)));
        if (instruction.empty()) throw std::invalid_argument("Instruction must not be empty");

        std::vector<int> ids;
        auto add = [&](const string &s) { data->encode(s, ids); };
        add("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n");
        add(description);
        add("  speaker_1:<|vision_start|><|vision_pad|><|vision_end|>\n");
        if (text.find("Genre: ") == string::npos || text.find("Mood: ") == string::npos ||
            text.find("Instrument: ") == string::npos || text.find("Theme: ") == string::npos ||
            text.find("Duration: ") == string::npos)
            add(" Text input:\n");
        add(text);
        add("<|im_end|>\n<|im_start|>assistant\n");
        add(instruction);
        add("<|im_end|><audio>");
        return ids;
    }
}

} // namespace ming
