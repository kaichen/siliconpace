#import <Foundation/Foundation.h>
#include "metal.hpp"
#include "siliconpace/pace.h"
#include <chrono>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <zlib.h>

namespace {
struct Pack { const void *data; size_t size; };
struct Translator;
extern "C" Translator *pt_load(const Pack *);
extern "C" void pt_free(Translator *);
extern "C" void pt_translate(Translator *, const char *const *, char **, size_t, bool, uint32_t, uint16_t);
extern "C" void pt_release(char *);

using Clock = std::chrono::steady_clock;
auto meter = std::unique_ptr<sp_pace_meter, decltype(&sp_pace_destroy)>(nullptr, sp_pace_destroy);
sp_pace_mode mode;
Clock::time_point last;
double budget, sampled;

struct Error { int code; NSString *message; };
void require(bool ok, NSString *message) {
    if (!ok) throw Error{400, message};
}

Pack readPack(NSString *dir, NSString *name, NSMutableArray *owners) {
    NSString *path = [dir stringByAppendingPathComponent:[name stringByAppendingString:@".ttpack"]];
    constexpr size_t limit = 256u << 20;
    int fd = open(path.fileSystemRepresentation, O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    NSData *bytes = nil;
    if (fd >= 0) {
        struct stat st{};
        bool valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && size_t(st.st_size) <= limit;
        void *map = valid ? mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        close(fd);
        if (map != MAP_FAILED)
            bytes = [[NSData alloc] initWithBytesNoCopy:map length:st.st_size deallocator:^(void *p, NSUInteger n) { munmap(p,n); }];
    } else {
        auto gz = gzopen([path stringByAppendingString:@".gz"].fileSystemRepresentation, "rb");
        if (gz) {
            auto data = [NSMutableData data];
            char chunk[65536];
            int n;
            while ((n = gzread(gz, chunk, sizeof chunk)) > 0 && data.length + n <= limit)
                [data appendBytes:chunk length:n];
            if (gzclose(gz) == Z_OK && n == 0) bytes = data;
        }
    }
    if (bytes.length < 8 || memcmp(bytes.bytes, "TTPACK03", 8))
        throw Error{503, @"Missing or invalid TinyTranslate pack."};
    [owners addObject:bytes];
    return {bytes.bytes, bytes.length};
}

bool language(id value) {
    return [value isKindOfClass:NSString.class] && [value length] >= 2 && [value length] <= 3 &&
           [value rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@"abcdefghijklmnopqrstuvwxyz"].invertedSet].location == NSNotFound;
}

int number(id value, int lo, int hi) {
    require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID()
            && [value doubleValue] == [value intValue] && [value intValue] >= lo && [value intValue] <= hi,
            @"Invalid beam or ctrl_mask.");
    return [value intValue];
}

struct Engine {
    NSString *dir, *pace, *backend, *pair = nil;
    std::unique_ptr<Translator, decltype(&pt_free)> model{nullptr,pt_free};

    void load(NSString *src, NSString *tgt) {
        NSString *key = [NSString stringWithFormat:@"%@-%@",src,tgt];
        if ([key isEqual:pair]) return;
        @autoreleasepool {
            __attribute__((objc_precise_lifetime)) NSMutableArray *owners = [NSMutableArray array];
            Pack packs[] = {readPack(dir,@"core",owners), readPack(dir,src,owners),
                            readPack(dir,[src stringByAppendingString:@"_in"],owners), readPack(dir,tgt,owners),
                            readPack(dir,[tgt stringByAppendingString:@"_out"],owners)};
            auto *next = pt_load(packs);
            if (!next) throw Error{503, @"Incompatible TinyTranslate packs."};
            reset_weights();
            model.reset(next);
            pair = key;
        }
    }

    NSDictionary *run(NSDictionary *req) {
        auto start = Clock::now();
        require(language(req[@"src"]) && language(req[@"tgt"]), @"Invalid src or tgt.");
        require((req[@"text"] != nil) != (req[@"texts"] != nil), @"Provide either text or texts.");
        NSArray *texts = req[@"texts"] ?: @[req[@"text"]];
        require([texts isKindOfClass:NSArray.class] && texts.count && texts.count <= 128, @"Expected 1–128 texts.");
        for (id text in texts)
            require([text isKindOfClass:NSString.class] && strlen([text UTF8String]) == [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding],
                    @"Expected UTF-8 strings without NUL.");
        int beam = number(req[@"beam"] ?: @1,1,2), mask = number(req[@"ctrl_mask"] ?: @0,0,1023);
        id html = req[@"is_html"] ?: @NO;
        require(CFGetTypeID((__bridge CFTypeRef)html) == CFBooleanGetTypeID(), @"Expected boolean is_html.");
        NSString *speed = req[@"pace"] ?: pace;
        require([@[@"eco",@"balanced",@"max"] containsObject:speed], @"Invalid pace.");
        mode = [speed isEqual:@"eco"] ? SP_PACE_ECO : [speed isEqual:@"max"] ? SP_PACE_MAX : SP_PACE_BALANCED;
        load(req[@"src"],req[@"tgt"]);
        sp_pace_reset(meter.get());
        budget = sp_pace_budget(mode,0);
        sampled = gpu_seconds = 0;
        projections = 0;
        last = Clock::now();
        std::vector<const char *> inputs;
        std::vector<char *> outputs(texts.count);
        // Small segments cannot amortize 28 encoder command buffers.
        use_gpu = [backend isEqual:@"metal"];
        for (NSString *text in texts) {
            inputs.push_back(text.UTF8String);
            if ([backend isEqual:@"auto"] && text.length >= 512) use_gpu = true;
        }
        if (use_gpu && [backend isEqual:@"auto"]) {
            static const bool available = enable_metal();
            use_gpu = available;
        }
        pt_translate(model.get(), inputs.data(), outputs.data(), texts.count, [html boolValue], beam, mask);
        auto result = [NSMutableArray array];
        for (char *out : outputs) {
            [result addObject:@(out)];
            pt_release(out);
        }
        return @{@"status":@"complete", @"backend":projections ? @"metal" : @"cpu", @"pace":speed,
                 @"gpu_projections":@(projections), @"gpu_ms":@(gpu_seconds*1000),
                 @"elapsed_ms":@(std::chrono::duration<double,std::milli>(Clock::now()-start).count()),
                 (req[@"text"] ? @"translation" : @"translations"):req[@"text"] ? result.firstObject : result};
    }
};

void emit(NSDictionary *obj) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:obj options:0 error:nil];
    std::cout.write((const char *)data.bytes, data.length) << std::endl;
}

int execute(Engine &engine, id req) {
    id seq = [req isKindOfClass:NSDictionary.class] ? req[@"id"] : nil;
    try {
        require([req isKindOfClass:NSDictionary.class], @"Expected JSON object.");
        NSMutableDictionary *reply = [engine.run(req) mutableCopy];
        if (seq) reply[@"id"] = seq;
        emit(reply);
        return 0;
    } catch (const Error &e) {
        emit(@{@"status":@"error", @"code":@(e.code), @"error":e.message, @"id":seq ?: NSNull.null});
        return 1;
    }
}
}

extern "C" void pt_tick() {
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    sp_pace_sample s{};
    if (sp_pace_read(meter.get(),gpu_seconds-sampled,&s)) {
        sampled = gpu_seconds;
        budget = sp_pace_budget(mode,s.pressure);
    }
    auto now = Clock::now();
    if (budget < 1 && now-last >= std::chrono::milliseconds(5))
        std::this_thread::sleep_for((now-last)*(1/budget-1));
    else if (budget < 1) return;
    last = Clock::now();
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2 || !strcmp(argv[1],"--help")) {
            puts("pacetranslate translate|worker [--models-dir DIR] [--backend auto|metal|cpu] [--pace eco|balanced|max]\n"
                 "  translate --src en --tgt zh (--text TEXT | --texts JSON_ARRAY) [--beam 1|2] [--is-html] [--ctrl-mask N]");
            return argc < 2;
        }
        bool worker = !strcmp(argv[1],"worker");
        if (!worker && strcmp(argv[1],"translate")) return 2;
        auto opts = [NSMutableDictionary dictionary];
        for (int i=2; i<argc; ++i) {
            NSString *arg = @(argv[i]);
            if ([arg isEqual:@"--is-html"]) { opts[@"is_html"] = @YES; continue; }
            if (++i == argc || ![@[@"--models-dir",@"--backend",@"--pace",@"--src",@"--tgt",@"--text",@"--texts",@"--beam",@"--ctrl-mask"] containsObject:arg]) return 2;
            NSString *key = [[arg substringFromIndex:2] stringByReplacingOccurrencesOfString:@"-" withString:@"_"];
            NSString *value = @(argv[i]);
            if ([key isEqual:@"texts"]) {
                NSData *data = [value dataUsingEncoding:NSUTF8StringEncoding];
                id texts = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                if (![texts isKindOfClass:NSArray.class]) return 2;
                opts[key] = texts;
            } else if ([key isEqual:@"beam"] || [key isEqual:@"ctrl_mask"]) {
                if (!value.length || strspn(argv[i],"0123456789") != strlen(argv[i])) return 2;
                opts[key] = @(value.longLongValue);
            } else opts[key] = value;
        }
        NSString *backend = opts[@"backend"] ?: @"auto";
        if (![@[@"auto",@"metal",@"cpu"] containsObject:backend]) return 2;
        if (opts[@"pace"] && ![@[@"eco",@"balanced",@"max"] containsObject:opts[@"pace"]]) return 2;
        if ([backend isEqual:@"metal"] && !enable_metal()) return 3;
        meter.reset(sp_pace_create());
        Engine engine{opts[@"models_dir"] ?: NSProcessInfo.processInfo.environment[@"TINYTRANSLATE_MODELS_DIR"] ?: @"models/tinytranslate",
                      opts[@"pace"] ?: @"balanced", backend};
        if (!worker) return execute(engine,opts);
        emit(@{@"status":@"ready", @"backend":pt_gpu() ? @"metal" : @"cpu"});
        std::string line;
        while (std::getline(std::cin,line)) @autoreleasepool {
            auto data = [NSData dataWithBytes:line.data() length:line.size()];
            execute(engine,[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]);
        }
        return 0;
    }
}
