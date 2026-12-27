#include "prepare.hpp"
#include "ming_manifest.hpp"

#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace ming {
namespace {
namespace fs = std::filesystem;
using std::string;
using std::runtime_error;

std::span<const manifest::File> files(const string &precision) {
    if (precision == "bf16") return manifest::bf16;
    if (precision == "q8") return manifest::q8;
    if (precision == "q4") return manifest::q4;
    throw runtime_error("Invalid precision: " + precision);
}

string sha256(const fs::path &path) {
    if (!fs::is_regular_file(path)) throw runtime_error("Missing model file: " + path.string());
    std::ifstream input(path, std::ios::binary);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    char buffer[65536];
    while (input.read(buffer, sizeof buffer) || input.gcount())
        CC_SHA256_Update(&ctx, buffer, CC_LONG(input.gcount()));
    if (!input.eof() || input.bad()) throw runtime_error("Cannot read " + path.string());
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    constexpr char hex[] = "0123456789abcdef";
    string result;
    for (auto byte : digest) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

void verify(const fs::path &path, const manifest::File &file) {
    if (sha256(path) != file.sha256)
        throw runtime_error("SHA-256 mismatch for " + path.string() + ", expected " + file.sha256);
}

void download(const fs::path &target, const manifest::File &file) {
    std::cout << "Downloading " << file.name << " via hf-mirror.com" << std::endl;
    string tmp = target.parent_path() / ("." + string(file.name) + ".XXXXXX");
    int fd = mkstemp(tmp.data());
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "Create model staging file");
    close(fd);
    struct Cleanup {
        const string &path;
        ~Cleanup() { unlink(path.c_str()); }
    } cleanup{tmp};

    NSTask *task = [NSTask new];
    task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/curl"];
    task.arguments = @[@"--disable", @"--proto", @"=https", @"--fail", @"--location",
                       @"--silent", @"--show-error", @"--retry", @"4", @"--retry-all-errors",
                       @"--connect-timeout", @"20", @"--speed-limit", @"1", @"--speed-time", @"90",
                       @"--output", @(tmp.c_str()), @(file.url)];
    NSError *error = nil;
    if (![task launchAndReturnError:&error]) throw runtime_error(error.localizedDescription.UTF8String);
    [task waitUntilExit];
    if (task.terminationStatus) throw runtime_error("Download failed for " + string(file.name));
    verify(tmp, file);
    // A competing installer may have published its copy. Never replace it.
    fs::create_hard_link(tmp, target);
}

// A direct checkpoint directory can contain the original or either portable pack.
string directPrecision(const fs::path &directory) {
    string digest = sha256(directory / "config.json");
    for (auto precision : {"bf16", "q8", "q4"})
        for (const auto &file : files(precision))
            if (string(file.name) == "config.json" && digest == file.sha256) return precision;
    throw runtime_error("SHA-256 mismatch for " + (directory / "config.json").string());
}
} // namespace

// A user who previously prepared BF16 may already have the published Q4/Q8
// payload in the conversion cache. Use only an exact digest match. Never
// quantize, fetch or write files on an inference request.
fs::path weightFile(const fs::path &directory, const fs::path &cache, const string &precision) {
    auto file = directory / "model.safetensors";
    if (precision == "bf16" || !fs::is_directory(cache) || !fs::is_regular_file(directory / "config.json"))
        return file;
    for (const auto &entry : files("bf16")) {
        if (string(entry.name) == "config.json" && sha256(directory / entry.name) != entry.sha256)
            return file;
    }
    auto prefix = "ming-" + precision + "-";
    for (const auto &item : fs::directory_iterator(cache)) {
        auto path = item.path();
        if (!path.filename().string().starts_with(prefix) || path.extension() != ".safetensors" ||
            !item.is_regular_file()) continue;
        for (const auto &entry : files(precision))
            if (string(entry.name) == "model.safetensors" && sha256(path) == entry.sha256) return path;
    }
    return file;
}

int prepare(int argc, char **argv) {
    auto binary = fs::canonical(NSBundle.mainBundle.executablePath.fileSystemRepresentation);
    fs::path directory = binary.parent_path().parent_path() / "models/ming-3.0-tts-0.5b";
    string precision;
    bool verifyOnly = false, packed = false;
    for (int i = 1; i < argc; ++i) {
        string key = argv[i];
        if (key == "--help" || key == "-h") {
            std::cout << "Usage: pacespeech prepare [--model DIR] [--precision q8|q4|bf16]\n"
                         "                          [--prequantized] [--verify-only] [--cache-dir DIR]\n"
                         "Downloads a pinned Q8 (default) or Q4 pack into DIR/q8 or DIR/q4,\n"
                         "or the original BF16 checkpoint into DIR. --verify-only runs offline.\n"
                         "--cache-dir is accepted for compatibility. No conversion cache is needed.\n";
            return 0;
        }
        if (key == "--verify-only") { verifyOnly = true; continue; }
        if (key == "--prequantized") { packed = true; continue; }
        if (key != "--model" && key != "--precision" && key != "--cache-dir")
            throw runtime_error("Unknown prepare option: " + key);
        if (++i >= argc || !*argv[i] || string(argv[i]).starts_with("--"))
            throw runtime_error("Missing value for " + key);
        if (key == "--model") directory = argv[i];
        if (key == "--precision") precision = argv[i];
    }
    if (packed && precision == "bf16") throw runtime_error("--prequantized requires --precision q8 or q4");
    bool direct = verifyOnly && fs::is_regular_file(directory / "model.safetensors");
    if (precision.empty()) precision = direct && !packed ? directPrecision(directory) : "q8";
    auto entries = files(precision);
    if (precision != "bf16" && (!direct || fs::exists(directory / precision)))
        directory /= precision;

    // Check all existing content before starting any transfer. The manifest places
    // model.safetensors last so a fresh partial download stays inactive.
    if (!verifyOnly) fs::create_directories(directory);
    std::vector<manifest::File> pending;
    for (const auto &file : entries) {
        auto target = directory / file.name;
        if (verifyOnly || fs::exists(fs::symlink_status(target))) {
            verify(target, file);
            std::cout << "Verified " << file.name << std::endl;
        } else {
            pending.push_back(file);
        }
    }
    for (const auto &file : pending) {
        download(directory / file.name, file);
        std::cout << "Verified " << file.name << std::endl;
    }
    std::cout << "Verified Ming " << precision << " at " << directory.string() << std::endl;
    return 0;
}
} // namespace ming
