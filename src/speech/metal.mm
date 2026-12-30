#include "metal.hpp"
#include "model/gguf.hpp"
#include "speech_shaders.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string_view>
#include <unistd.h>

namespace ming {
namespace {
[[noreturn]] void invalid(const std::string &name) {
    throw std::runtime_error("Invalid Ming checkpoint: " + name);
}
std::string describe(NSError *error) {
    return error.localizedDescription.UTF8String ?: "Metal error";
}
}

// Safetensors uses byte offsets, not Metal buffer alignment. Q8 uses an odd
// header length. Keep large packed matrices in a read-only mapping and pass
// their low offset bits to the kernel. Realign only misaligned BF16 fields.
Weights::Weights(id<MTLDevice> device, const std::string &file, const std::string &precision) {
    auto mapping = std::make_shared<flash::Mapping>(file);
    auto size = mapping->size();
    if (size < 10) invalid("header");
    uint64_t length;
    std::memcpy(&length, mapping->data(), 8);
    if (length > size - 8 || length > 16 * 1024 * 1024) invalid("header length");
    NSData *json = [NSData dataWithBytes:mapping->data() + 8 length:length];
    NSDictionary *entries = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
    if (![entries isKindOfClass:NSDictionary.class]) invalid("metadata");
    size_t page = getpagesize(), rounded = (size + page - 1) / page * page;
    if (device && rounded > device.maxBufferLength) invalid("model exceeds GPU buffer limit");
    id<MTLBuffer> mapped = [device newBufferWithBytesNoCopy:const_cast<std::byte *>(mapping->data())
        length:rounded options:MTLResourceStorageModeShared deallocator:^(void *, NSUInteger) {
            (void)mapping; // retain the file mapping for the lifetime of the Metal buffer
        }];
    if (device && !mapped) throw std::runtime_error("Cannot expose Ming checkpoint to Metal");
    for (NSString *key in entries) {
        if ([key isEqualToString:@"__metadata__"] || [key hasPrefix:@"audio.encoder."]) continue;
        std::string name = key.UTF8String;
        NSDictionary *t = entries[key];
        if (![t isKindOfClass:NSDictionary.class]) invalid(name);
        NSArray *range = t[@"data_offsets"], *shape = t[@"shape"];
        NSString *type = t[@"dtype"];
        if (![range isKindOfClass:NSArray.class] || range.count != 2 ||
            ![range[0] isKindOfClass:NSNumber.class] || ![range[1] isKindOfClass:NSNumber.class] ||
            ![type isKindOfClass:NSString.class] || ![shape isKindOfClass:NSArray.class]) invalid(name);
        size_t start = [range[0] unsignedLongLongValue], end = [range[1] unsignedLongLongValue];
        if (start >= end || end > size - 8 - length) invalid(name);
        size_t bytes = end - start;
        start += 8 + length;
        Entry e{{mapped, start}, {}, type.UTF8String};
        size_t expected = e.dtype == "BF16" ? 2 : 4;
        if (e.dtype != "BF16" && e.dtype != "U32" && e.dtype != "F32") invalid(name);
        for (NSNumber *dim in shape) {
            if (![dim isKindOfClass:NSNumber.class]) invalid(name);
            size_t count = dim.unsignedLongLongValue;
            if (!count || count > bytes / expected) invalid(name);
            expected *= count;
            e.shape.push_back(count);
        }
        if (expected != bytes) invalid(name);
        if (device && e.dtype == "BF16" && start % 4) {
            auto copy = [device newBufferWithBytes:mapping->data()+start length:bytes options:MTLResourceStorageModeShared];
            if (!copy) throw std::runtime_error("Cannot align Ming tensor " + name);
            e.buffer = {copy};
        }
        index.emplace(name, std::move(e));
    }
    const auto &probe = entry("model.model.layers.2.mlp.down_proj.weight");
    std::string actual = probe.dtype == "BF16" ? "bf16" : probe.shape == std::vector<size_t>{896,608} ? "q4" : "q8";
    if (precision != actual)
        throw std::runtime_error("Ming checkpoint is " + actual + ". Run pacespeech prepare --precision " +
                                 precision + " or select matching weights.");
}

const Weights::Entry &Weights::entry(const std::string &name) const {
    auto it = index.find(name);
    if (it == index.end()) invalid("missing " + name);
    return it->second;
}

Buffer Weights::vector(const std::string &name, u32 size) const {
    const auto &t = entry(name);
    if (t.dtype != "BF16" || t.shape != std::vector<size_t>{size}) invalid(name);
    return t.buffer;
}

Linear Weights::linear(const std::string &name, u32 in, u32 out, bool bias) const {
    const auto &w = entry(name + ".weight");
    Linear layer{w.buffer, {}, {}, {}, in, out, 16};
    if (bias) layer.bias = vector(name + ".bias", out);
    if (w.dtype == "BF16" && w.shape == std::vector<size_t>{out, in}) return layer;
    if (w.dtype != "U32" || w.shape.size() != 2 || w.shape[0] != out || in % 64) invalid(name);
    if (w.shape[1] == in / 4) layer.bits = 8;
    else if (w.shape[1] == in / 8) layer.bits = 4;
    else invalid(name);
    auto group = [&](const char *suffix) {
        const auto &field = entry(name + suffix);
        if (field.dtype != "BF16" || field.shape != std::vector<size_t>{out, in / 64}) invalid(name + suffix);
        return field.buffer;
    };
    layer.scale = group(".scales");
    layer.offset = group(".biases");
    return layer;
}

void Linear::embed(int token, BF *dst) const {
    if (token < 0 || u32(token) >= out) invalid("token outside vocabulary");
    size_t row = size_t(token) * in;
    if (bits == 16) {
        std::memcpy(dst, weight.data() + row, in * sizeof(BF));
        return;
    }
    auto *q = weight.data<uint8_t>() + row * bits / 8;
    for (u32 i = 0; i < in; i += 64) {
        const auto g = (row + i) / 64;
        float s = f32(scale.data()[g]), b = f32(offset.data()[g]);
        for (u32 j = i; j < i + 64; ++j) {
            unsigned n = bits == 8 ? q[j] : (q[j / 2] >> (4 * (j % 2))) & 15;
            dst[j] = bf(s * n + b);
        }
    }
}

Metal::Metal() : device(MTLCreateSystemDefaultDevice()), queue([device newCommandQueue]) {
    if (!queue)
        throw std::runtime_error("PaceSpeech requires Apple silicon and Metal");
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_2;
    NSError *err = nil;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:shaders] options:options error:&err];
    if (!library) throw std::runtime_error(describe(err));

    namespace fs = std::filesystem;
    fs::path cacheDir;
    if (const char *env = std::getenv("PACESPEECH_SHADER_CACHE")) {
        if (*env) cacheDir = env;
    } else if (const char *home = std::getenv("HOME")) {
        if (*home) cacheDir = fs::path(home) / ".cache/siliconpace/pacespeech/shaders";
    }
    fs::path archivePath;
    id<MTLBinaryArchive> archive = nil;
    bool loadedFromDisk = false, archiveChanged = false;
    if (!cacheDir.empty()) {
        std::error_code ec;
        fs::create_directories(cacheDir, ec);
        unsigned char digest[CC_SHA256_DIGEST_LENGTH]{};
        CC_SHA256(shaders, CC_LONG(std::strlen(shaders)), digest);
        static constexpr char hex[] = "0123456789abcdef";
        std::string hash;
        hash.reserve(CC_SHA256_DIGEST_LENGTH * 2);
        for (unsigned char b : digest) {
            hash.push_back(hex[b >> 4]);
            hash.push_back(hex[b & 0xf]);
        }
        const auto ver = NSProcessInfo.processInfo.operatingSystemVersion;
        std::string build = NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String ?: "macos";
        for (char &c : build) if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
        archivePath = cacheDir / (hash + "-" + std::to_string(device.registryID) + "-" +
                                  std::to_string(ver.majorVersion) + "." +
                                  std::to_string(ver.minorVersion) + "." +
                                  std::to_string(ver.patchVersion) + "-" + build + ".metalarc");
        MTLBinaryArchiveDescriptor *archiveDesc = [MTLBinaryArchiveDescriptor new];
        if (fs::is_regular_file(archivePath, ec)) {
            archiveDesc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archivePath.c_str()]];
            loadedFromDisk = true;
        }
        NSError *archErr = nil;
        archive = [device newBinaryArchiveWithDescriptor:archiveDesc error:&archErr];
        if (!archive && archiveDesc.url) {
            archiveDesc.url = nil;
            loadedFromDisk = false;
            archive = [device newBinaryArchiveWithDescriptor:archiveDesc error:&archErr];
        }
    }

    auto pipeline = [&](NSString *name) {
        NSError *error = nil;
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) throw std::runtime_error("Missing speech kernel " + std::string(name.UTF8String));
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = function;
        id<MTLComputePipelineState> p = nil;
        if (archive) {
            desc.binaryArchives = @[archive];
            if (loadedFromDisk) {
                p = [device newComputePipelineStateWithDescriptor:desc
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
                if (p) ++archiveHits;
            }
            if (!p && [archive addComputePipelineFunctionsWithDescriptor:desc error:&error])
                archiveChanged = true;
        }
        if (!p) {
            desc.binaryArchives = nil;
            p = [device newComputePipelineStateWithDescriptor:desc
                options:MTLPipelineOptionNone reflection:nil error:&error];
        }
        if (!p) throw std::runtime_error(describe(error));
        return p;
    };
    dynamicCaching = [device supportsFamily:MTLGPUFamilyApple9];
    auto flag = [&](const char *name, bool fallback) {
        const char *v = std::getenv(name);
        if (v && (std::string_view(v) == "1" || std::string_view(v) == "on")) return true;
        if (v && (std::string_view(v) == "0" || std::string_view(v) == "off")) return false;
        return fallback;
    };
    directMM = flag("PACESPEECH_DIRECT_MM", flag("PACESPEECH_DIRECT", dynamicCaching));
    unretainedCB = !flag("PACESPEECH_RETAINED_CB", false);
    for (int i = 0; i < 3; ++i) {
        NSString *fmt = @[@"q4", @"q8", @"bf16"][i];
        mv[i] = pipeline([@"ming_mv_" stringByAppendingString:fmt]);
        mm[i] = pipeline([@"ming_mm_" stringByAppendingString:fmt]);
        if (directMM) mmDirect[i] = pipeline([@"ming_mm_direct_" stringByAppendingString:fmt]);
        small[i] = pipeline([@"ming_small_" stringByAppendingString:fmt]);
    }
    qkv = pipeline(@"ming_qkv");
    norm = pipeline(@"ming_rms");
    swiglu = pipeline(@"ming_swiglu");
    gelu = pipeline(@"ming_gelu");
    silu = pipeline(@"ming_silu");
    rope = pipeline(@"ming_rope_cache");
    causal = pipeline(@"ming_causal");
    decode = pipeline(@"ming_decode");
    acoustic = pipeline(@"ming_short");
    acousticSelect = pipeline(@"ming_short_select");
    condition = pipeline(@"ming_condition");
    euler = pipeline(@"ming_euler");
    cls = pipeline(@"ming_cls");
    upsample = pipeline(@"ming_upsample");
    auto probe = pipeline(@"ming_probe_lane_map");
    if (archiveChanged && archive && !archivePath.empty()) {
        const auto uuid = NSUUID.UUID.UUIDString.UTF8String ?: "0";
        const auto temp = archivePath.string() + "." + std::to_string(getpid()) + "." + uuid + ".tmp";
        NSURL *tmpUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:temp.c_str()]];
        NSError *saveErr = nil;
        std::error_code saveEc;
        if ([archive serializeToURL:tmpUrl error:&saveErr])
            fs::rename(temp, archivePath, saveEc);
        fs::remove(temp, saveEc);
    }
    zero = make(1024);
    directLaneOk = false;
    const char *forceFail = std::getenv("SILICONPACE_FORCE_LANE_PROBE_FAIL");
    if (!(forceFail && std::string_view(forceFail) == "1")) {
        auto fIn = [device newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
        auto hIn = [device newBufferWithLength:64 * sizeof(_Float16) options:MTLResourceStorageModeShared];
        auto aIn = [device newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
        auto bIn = [device newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
        auto fMap = [device newBufferWithLength:32 * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        auto hMap = [device newBufferWithLength:32 * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        auto mmaOut = [device newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
        if (!fIn || !hIn || !aIn || !bIn || !fMap || !hMap || !mmaOut)
            throw std::runtime_error("PaceSpeech lane probe buffer allocation failed");
        auto *fp = static_cast<float *>(fIn.contents);
        auto *hp = static_cast<_Float16 *>(hIn.contents);
        auto *ap = static_cast<float *>(aIn.contents);
        auto *bp = static_cast<float *>(bIn.contents);
        for (u32 i = 0; i < 64; ++i) {
            u32 r = i / 8, c = i % 8;
            fp[i] = float(i);
            hp[i] = _Float16(i);
            ap[i] = float(r + 1) * 0.5f + float(c) * 0.25f;
            bp[i] = float(c + 1) * 0.25f - float(r) * 0.125f;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:probe];
        [enc setBuffer:fIn offset:0 atIndex:0];
        [enc setBuffer:hIn offset:0 atIndex:1];
        [enc setBuffer:aIn offset:0 atIndex:2];
        [enc setBuffer:bIn offset:0 atIndex:3];
        [enc setBuffer:fMap offset:0 atIndex:4];
        [enc setBuffer:hMap offset:0 atIndex:5];
        [enc setBuffer:mmaOut offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        bool ok = (cb.status == MTLCommandBufferStatusCompleted);
        if (ok) {
            const auto *fm = static_cast<const float *>(fMap.contents);
            const auto *hm = static_cast<const float *>(hMap.contents);
            for (u32 lane = 0; lane < 32 && ok; ++lane) {
                u32 row = (lane / 4 & 4) + (lane / 2 & 3);
                u32 col = (lane / 4 & 2) * 2 + (lane % 2) * 2;
                float e0 = float(row * 8 + col), e1 = float(row * 8 + col + 1);
                if (fm[2 * lane] != e0 || fm[2 * lane + 1] != e1 ||
                    hm[2 * lane] != e0 || hm[2 * lane + 1] != e1)
                    ok = false;
            }
            const auto *mo = static_cast<const float *>(mmaOut.contents);
            for (u32 r = 0; r < 8 && ok; ++r) {
                for (u32 c = 0; c < 8 && ok; ++c) {
                    float expected = 0;
                    for (u32 k = 0; k < 8; ++k) expected += ap[r * 8 + k] * bp[k * 8 + c];
                    if (mo[r * 8 + c] != expected) ok = false;
                }
            }
        }
        directLaneOk = ok;
    }
    if (!directLaneOk) directMM = false;
}

Buffer Metal::make(size_t elements) const {
    auto buf = [device newBufferWithLength:elements * sizeof(BF) options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("PaceSpeech GPU allocation failed");
    return {buf};
}

void Metal::begin() {
    if (commands || encoder)
        throw std::logic_error("PaceSpeech command buffer already active");
    commands = unretainedCB ? [queue commandBufferWithUnretainedReferences] : [queue commandBuffer];
    if (!commands) throw std::runtime_error("PaceSpeech GPU unavailable");
    encoder = [commands computeCommandEncoder];
    if (!encoder) {
        commands = nil;
        throw std::runtime_error("PaceSpeech GPU unavailable");
    }
}

void Metal::finish() {
    [encoder endEncoding];
    encoder = nil;
    [commands commit];
    [commands waitUntilCompleted];
    auto error = commands.error;
    seconds += std::max(0.0, commands.GPUEndTime - commands.GPUStartTime);
    commands = nil;
    if (error) throw std::runtime_error(describe(error));
}

void Metal::linear(const Linear &op, const Buffer &x, const Buffer &out, u32 rows,
                   Activation act, u32 refRows) const {
    u32 refM = refRows ? refRows : rows;
    unsigned f = op.bits == 4 ? 0 : op.bits == 8 ? 1 : 2;
    bool vec = op.out < 8 || refM == 1 || (rows <= 4 && refM <= 4 && op.bits != 8);
    bool thin = directLaneOk && !vec && rows <= 24 && op.out % 8 == 0 && op.in % 32 == 0;
    u32 shift = op.weight.offset % 4;
    auto aligned = Buffer{op.weight.object, op.weight.offset - shift};
    Pipeline p = vec ? mv[f]
               : thin ? small[f]
                      : (directMM && op.in % 32 == 0 ? mmDirect[f] : mm[f]);
    activate(p, {
        x, aligned, op.scale.object ? op.scale : zero, op.offset.object ? op.offset : zero,
        op.bias.object ? op.bias : zero, out});
    u32 flags = u32(op.bias.object != nil) | u32(act);
    arg(6, std::array<u32,6>{rows, op.out, op.in, flags, shift, refM});
    auto groups = vec ? MTLSizeMake(op.out, rows, 1)
                : thin ? MTLSizeMake(op.out / 8, 1, 1)
                       : MTLSizeMake((op.out + 31) / 32, (rows + 31) / 32, 1);
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Metal::acousticQKV(const Linear &q, const Linear &k, const Linear &v, const Buffer &input,
                        const Buffer &outQ, const Buffer &outK, const Buffer &outV, u32 rows) const {
    const u32 shift = q.weight.offset % 4;
    if (!directLaneOk || q.bits != 8 || k.bits != 8 || v.bits != 8 || rows > 24 ||
        k.weight.offset % 4 != shift || v.weight.offset % 4 != shift) {
        linear(q, input, outQ, rows);
        linear(k, input, outK, rows);
        linear(v, input, outV, rows);
        return;
    }
    auto base = [shift](const Linear &l) { return Buffer{l.weight.object, l.weight.offset - shift}; };
    activate(qkv, {input, base(q), q.scale, q.offset, q.bias, outQ,
                          base(k), k.scale, k.offset, k.bias, outK,
                          base(v), v.scale, v.offset, v.bias, outV});
    arg(16, std::array<u32,6>{rows, q.out, q.in, 1, shift, rows});
    [encoder dispatchThreadgroups:MTLSizeMake(q.out / 8, 3, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Metal::rms(const Buffer &x, const Buffer &weight, const Buffer &out, u32 rows, u32 width,
                const Buffer &delta, u32 stride, u32 select, bool compactDelta) const {
    activate(norm, {x, delta.object ? delta : zero, weight, out});
    u32 add = delta.object ? (compactDelta ? 2u : 1u) : 0u;
    arg(4, std::array<u32,4>{width, add, stride, select});
    launch(rows * 128, 128);
}
} // namespace ming
