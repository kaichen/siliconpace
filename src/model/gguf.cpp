#include "gguf.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace flash {
namespace {
[[noreturn]] void invalid(const std::string& why) { throw std::runtime_error("GGUF: " + why); }
size_t mul(uint64_t a, uint64_t b) {
    if (b && a > SIZE_MAX / b) invalid("size overflow");
    return a * b;
}
struct Reader {
    std::span<const std::byte> rest;
    std::span<const std::byte> take(uint64_t size) {
        if (size > rest.size()) invalid("truncated file");
        auto bytes = rest.first(size);
        rest = rest.subspan(size);
        return bytes;
    }
    template<class T> T read() {
        T value;
        std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
        return value;
    }
    std::string_view string() {
        auto bytes = take(read<uint64_t>());
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }
};
size_t scalar_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: invalid("invalid metadata scalar type");
    }
}
void skip(Reader& r, uint32_t type) {
    if (type == 8) { r.string(); return; }
    if (type == 9) {
        const auto element = r.read<uint32_t>();
        const auto count = r.read<uint64_t>();
        if (element == 8) {
            if (count > r.rest.size() / 8) invalid("invalid string array size");
            for (uint64_t i = 0; i < count; ++i) r.string();
        } else r.take(mul(count, scalar_size(element)));
        return;
    }
    r.take(scalar_size(type));
}
}
Mapping::Mapping(const std::filesystem::path& path,Mode mode) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd == -1) throw std::runtime_error("cannot open " + path.string());
    struct stat st {};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        throw std::runtime_error("expected a non-empty regular file: " + path.string());
    }
    size_ = static_cast<size_t>(st.st_size);
    // Immutable file-backed weights can share clean pages with Metal without COW.
    void* address = mmap(nullptr, size_, PROT_READ, mode==Mode::shared ? MAP_SHARED : MAP_PRIVATE, fd, 0);
    close(fd);
    if (address == MAP_FAILED) throw std::runtime_error("mmap failed for " + path.string());
    data_ = static_cast<const std::byte*>(address);
}
Mapping::~Mapping() { munmap(const_cast<std::byte*>(data_), size_); }

const char* type_name(WeightType type) {
    switch (type) {
        case WeightType::f32: return "F32";
        case WeightType::f16: return "F16";
        case WeightType::q4_0: return "Q4_0";
        case WeightType::q8_0: return "Q8_0";
        case WeightType::q3_k: return "Q3_K";
        case WeightType::q4_k: return "Q4_K";
        case WeightType::q5_k: return "Q5_K";
        case WeightType::q6_k: return "Q6_K";
    }
    invalid("unsupported tensor type " + std::to_string(uint32_t(type)));
}
size_t row_bytes(WeightType type, uint64_t columns) {
    size_t block = 1, bytes = 0;
    switch (type) {
        case WeightType::f32: bytes = 4; break;
        case WeightType::f16: bytes = 2; break;
        case WeightType::q4_0: block = 32; bytes = 18; break;
        case WeightType::q8_0: block = 32; bytes = 34; break;
        case WeightType::q3_k: block = 256; bytes = 110; break;
        case WeightType::q4_k: block = 256; bytes = 144; break;
        case WeightType::q5_k: block = 256; bytes = 176; break;
        case WeightType::q6_k: block = 256; bytes = 210; break;
        default: invalid("unsupported tensor type " + std::to_string(uint32_t(type)));
    }
    if (!columns || columns % block) invalid("invalid tensor row for " + std::string(type_name(type)));
    return mul(columns / block, bytes);
}
void dequantize_q3_k(std::span<const std::byte,110> block,std::span<float,256> values) {
    _Float16 d;
    std::memcpy(&d,block.data()+108,sizeof(d));
    auto get=[&](size_t at) { return std::to_integer<uint32_t>(block[at]); };
    for (uint32_t group=0;group<16;++group) {
        const uint32_t lo=get(96+(group&7))>>(4*(group>>3));
        const uint32_t hi=get(104+(group&3))>>(2*(group>>2));
        const float scale=float(d)*float(int((lo&15)|((hi&3)<<4))-32);
        for (uint32_t j=16*group;j<16*group+16;++j) {
            const uint32_t bit=(j>>5)&7;
            const uint32_t low=(get(32+32*(j>>7)+(j&31))>>(2*(bit&3)))&3;
            const int code=int(low)-((get(j&31)&(1u<<bit)) ? 0 : 4);
            values[j]=scale*float(code);
        }
    }
}
Gguf::Gguf(const std::filesystem::path& path) : map_(std::make_shared<Mapping>(path,Mapping::Mode::shared)) {
    static_assert(std::endian::native == std::endian::little);
    Reader r{{map_->data(), map_->size()}};
    if (r.read<uint32_t>() != 0x46554747 || r.read<uint32_t>() != 3)
        invalid("expected little-endian GGUF v3");
    const auto tensor_count = r.read<uint64_t>(), meta_count = r.read<uint64_t>();
    if (meta_count > r.rest.size() / 12 || tensor_count > r.rest.size() / 32)
        invalid("invalid directory counts");
    for (uint64_t i = 0; i < meta_count; ++i) {
        const auto key = r.string();
        const auto type = r.read<uint32_t>();
        auto value = r.rest;
        skip(r, type);
        if (!metadata_.emplace(key, Meta{type, value.first(value.size() - r.rest.size())}).second)
            invalid("duplicate key " + std::string(key));
    }
    if (has("general.alignment")) alignment_ = u32("general.alignment");
    if (!std::has_single_bit(alignment_) || alignment_ < 4) invalid("invalid general.alignment");
    for (uint64_t i = 0; i < tensor_count; ++i) {
        Tensor t{};
        t.name = r.string();
        const uint32_t rank = r.read<uint32_t>();
        if (rank == 0 || rank > 4) invalid("invalid rank: " + std::string(t.name));
        for (uint32_t d = 0; d < rank; ++d) {
            const auto extent = r.read<uint64_t>();
            if (!extent) invalid("zero extent: " + std::string(t.name));
            t.shape.push_back(extent);
        }
        t.type = static_cast<WeightType>(r.read<uint32_t>());
        t.offset = r.read<uint64_t>();
        t.bytes = row_bytes(t.type, t.shape.front());
        for (size_t d = 1; d < t.shape.size(); ++d) t.bytes = mul(t.bytes, t.shape[d]);
        if (t.offset % alignment_) invalid("unaligned tensor " + std::string(t.name));
        const auto name = t.name;
        if (!tensors_.emplace(name, std::move(t)).second) invalid("duplicate tensor " + std::string(name));
    }
    const auto used = map_->size() - r.rest.size();
    const auto padding = (alignment_ - used % alignment_) % alignment_;
    r.take(padding);
    const auto data_start = used + padding;
    std::vector<const Tensor*> ordered;
    for (auto& [name, tensor] : tensors_) {
        if (tensor.offset > r.rest.size() || tensor.bytes > r.rest.size() - tensor.offset)
            invalid("tensor exceeds file: " + std::string(name));
        tensor.offset += data_start;
        ordered.push_back(&tensor);
    }
    std::ranges::sort(ordered, {}, &Tensor::offset);
    size_t end = data_start;
    for (const auto* tensor : ordered) {
        if (tensor->offset < end) invalid("overlapping tensor " + std::string(tensor->name));
        end = tensor->offset + tensor->bytes;
    }
}
const Gguf::Meta& Gguf::get(std::string_view key, uint32_t type) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end() || it->second.type != type) invalid("missing or mistyped " + std::string(key));
    return it->second;
}
uint32_t Gguf::u32(std::string_view key) const { return Reader{get(key, 4).value}.read<uint32_t>(); }
float Gguf::f32(std::string_view key) const { return Reader{get(key, 6).value}.read<float>(); }
bool Gguf::boolean(std::string_view key) const {
    const auto v = Reader{get(key, 7).value}.read<uint8_t>();
    if (v > 1) invalid("invalid boolean " + std::string(key));
    return v != 0;
}
std::string_view Gguf::string(std::string_view key) const { return Reader{get(key, 8).value}.string(); }
std::vector<std::string_view> Gguf::strings(std::string_view key) const {
    Reader r{get(key, 9).value};
    if (r.read<uint32_t>() != 8) invalid("expected string array " + std::string(key));
    const auto size = r.read<uint64_t>();
    std::vector<std::string_view> result;
    result.reserve(size);
    for (uint64_t i = 0; i < size; ++i) result.push_back(r.string());
    return result;
}
const Tensor* Gguf::find(std::string_view name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::tensor(std::string_view name) const {
    if (const auto* t = find(name)) return *t;
    invalid("missing tensor " + std::string(name));
}
std::span<const float> Gguf::floats(const Tensor& tensor) const {
    if (tensor.type != WeightType::f32) invalid("expected F32: " + std::string(tensor.name));
    return {reinterpret_cast<const float*>(map_->data() + tensor.offset), tensor.bytes / 4};
}
}
