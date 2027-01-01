#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace flash {
enum class WeightType : uint32_t { f32 = 0, f16 = 1, q4_0 = 2, q8_0 = 8, q3_k = 11, q4_k = 12, q5_k = 13, q6_k = 14 };
const char* type_name(WeightType type);
size_t row_bytes(WeightType type, uint64_t columns);
void dequantize_q3_k(std::span<const std::byte,110> block,std::span<float,256> values);

class Mapping {
public:
    enum class Mode {private_copy,shared};
    explicit Mapping(const std::filesystem::path& path,Mode mode=Mode::private_copy);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    const std::byte* data() const { return data_; }
    size_t size() const { return size_; }
private:
    const std::byte* data_ = nullptr;
    size_t size_ = 0;
};

struct Tensor {
    std::string_view name;
    std::vector<uint64_t> shape;
    WeightType type;
    size_t offset, bytes;
};

class Gguf {
public:
    explicit Gguf(const std::filesystem::path& path);
    bool has(std::string_view key) const { return metadata_.contains(key); }
    uint32_t u32(std::string_view key) const;
    float f32(std::string_view key) const;
    bool boolean(std::string_view key) const;
    std::string_view string(std::string_view key) const;
    std::vector<std::string_view> strings(std::string_view key) const;
    const Tensor& tensor(std::string_view name) const;
    const Tensor* find(std::string_view name) const;
    std::span<const float> floats(const Tensor& tensor) const;
    std::shared_ptr<const Mapping> mapping() const { return map_; }
    size_t alignment() const { return alignment_; }
    const auto& tensors() const { return tensors_; }
private:
    struct Meta { uint32_t type; std::span<const std::byte> value; };
    const Meta& get(std::string_view name, uint32_t type) const;
    std::shared_ptr<const Mapping> map_;
    std::unordered_map<std::string_view, Meta> metadata_;
    std::unordered_map<std::string_view, Tensor> tensors_;
    size_t alignment_ = 32;
};
}
