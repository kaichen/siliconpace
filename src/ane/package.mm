#include "app_paths.hpp"
#include "package.hpp"
#include "encoder.hpp"
#include "coreml_export.hpp"
#import <Foundation/Foundation.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/file.h>
#include <unistd.h>

namespace flash {
namespace fs=std::filesystem;
namespace {
NSURL* uv_executable() {
    for (NSString* directory in [NSProcessInfo.processInfo.environment[@"PATH"] componentsSeparatedByString:@":"]) {
        NSString* path=[directory stringByAppendingPathComponent:@"uv"];
        if ([NSFileManager.defaultManager isExecutableFileAtPath:path]) return [NSURL fileURLWithPath:path];
    }
    throw std::runtime_error("Core ML export requires uv on PATH");
}

fs::path install_exporter(const fs::path& directory) {
    // Different GGUFs can share the same exporter and frozen environment.
    // Atomic writes keep concurrent initial installations safe.
    for (const auto& source:coreml_sources) {
        const auto path=directory/source.path;
        fs::create_directories(path.parent_path());
        NSError* error=nil;
        if (![@(source.text) writeToFile:@(path.c_str()) atomically:YES encoding:NSUTF8StringEncoding error:&error])
            throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    return directory/"tools/coreml";
}

// stdout and stderr inherit the locked log descriptor. The lock survives
// the transcriber exiting and is released by the OS even on exporter failure.
void prepare(AnePackage& package,const fs::path& model,std::string_view sha,bool wait) {
    const auto& target=package.directory;
    fs::create_directories(target.parent_path());
    package.log=target.string()+".log";
    const int fd=open(package.log.c_str(),O_WRONLY|O_CREAT|O_APPEND|O_NOFOLLOW|O_CLOEXEC,0600);
    if (fd<0) throw std::runtime_error(std::strerror(errno));
    NSFileHandle* log=[[NSFileHandle alloc] initWithFileDescriptor:fd closeOnDealloc:YES];
    package.status="preparing";
    if (wait) std::cerr<<"PaceTranscribe: waiting for Core ML encoder (log: "<<package.log<<")\n";
    if (flock(fd,LOCK_EX|(wait ? 0 : LOCK_NB))) {
        if (!wait && errno==EWOULDBLOCK) return;
        throw std::runtime_error(std::strerror(errno));
    }
    // Someone else may have finished while we were opening the log.
    if (AneEncoder::has_package(target,sha,true)) {
        package.status="hit";
        return;
    }
    NSTask* task=[NSTask new];
    task.executableURL=uv_executable();
    const auto tools=install_exporter(target.parent_path()/"exporter");
    const auto worker=tools/"cache_encoder.py";
    task.arguments=@[@"run",@"--project",@(tools.c_str()),@"--frozen",@"python",
                     @"-E",@"-s",@"-B",@(worker.c_str()),@(model.c_str()),@(target.c_str()),
                     NSBundle.mainBundle.executablePath];
    task.standardInput=NSFileHandle.fileHandleWithNullDevice;
    task.standardOutput=log;
    task.standardError=log;
    task.qualityOfService=NSQualityOfServiceUtility;
    if (ftruncate(fd,0)) throw std::runtime_error(std::strerror(errno));
    NSError* error=nil;
    if (![task launchAndReturnError:&error]) throw std::runtime_error(error.localizedDescription.UTF8String);
    [log closeFile];
    if (wait) {
        [task waitUntilExit];
        if (task.terminationStatus || !AneEncoder::has_package(target,sha,true))
            throw std::runtime_error("Core ML export failed");
        package.status="built";
    }
}
}

AnePackage resolve_ane_package(const RunConfig& config,std::string_view sha,WeightType type,bool replay) {
    if (!config.ane_model_dir.empty()) return {config.ane_model_dir,{},"explicit",{}};
    AnePackage package;
    @autoreleasepool {
        try {
            const auto* override_dir=app_env("ANE_CACHE_DIR");
            if (!override_dir) {
                // Keep existing manual installations working, including the
                // original --ane path, but never reuse a different GGUF.
                const fs::path base="build/coreml";
                if (config.ane!=AneMode::adaptive && AneEncoder::has_package(base/"full-q8_0",sha,false))
                    return {base/"full-q8_0",{},"prebuilt",{}};
                const auto legacy=base/(type==WeightType::q3_k ? "full-ane-v2-q3_k_s-s6" :
                    type==WeightType::q4_0 ? "full-ane-v2-q4_0-s6" : "full-ane-v2-s6-w8-ch");
                if (AneEncoder::has_package(legacy,sha,false)) return {legacy,{},"prebuilt",{}};
            }
            if (type!=WeightType::q8_0 && type!=WeightType::q4_0 && type!=WeightType::q3_k)
                throw std::runtime_error("no Core ML exporter for this weight format");
            if (override_dir && !*override_dir) throw std::runtime_error("Core ML cache disabled");
            const fs::path root=override_dir ? fs::absolute(override_dir) :
                app_cache(NSHomeDirectory().fileSystemRepresentation)/"coreml";
            package.directory=root/coreml_recipe/sha;
            if (AneEncoder::has_package(package.directory,sha,true)) return {package.directory,{},"hit",{}};
            // Only this rename changed the exporter metadata without changing the graph
            // or dependencies. Future recipes must not inherit the old encoder.
            if (std::string_view(coreml_recipe)=="full-s6-w8-26858a58e5e6a386") {
                const auto previous=root/"full-s6-w8-ab74118a8488e514"/sha;
                if (AneEncoder::has_package(previous,sha,true)) return {previous,{},"hit",{}};
            }
            if (replay) throw std::runtime_error("Core ML routing replay needs an existing package");
            prepare(package,fs::absolute(config.model),sha,config.ane==AneMode::encoder_only);
        } catch (const std::exception& e) {
            package.status="unavailable";
            package.error=e.what();
        }
    }
    if (!package.ready()) {
        std::cerr<<"PaceTranscribe: "<<(package.error.empty() ? "preparing Core ML encoder" : package.error)
                 <<", using Metal for this transcription";
        if (!package.log.empty()) std::cerr<<" (log: "<<package.log<<")";
        std::cerr<<'\n';
    }
    return package;
}
}
