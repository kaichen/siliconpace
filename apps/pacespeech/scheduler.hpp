#pragma once

#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include "prompt.hpp"
#include "pace/metrics.hpp"
#include <chrono>
#include <cmath>
#include <sstream>
#include <thread>

namespace ming {

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Pace {
    sp_pace_meter *meter;
    sp_pace_mode mode;
    flash::PaceStats stats;
    uint32_t pressure = 0;
    double budget, lastGPU, wait = 0;
    Clock::time_point last = Clock::now();

    Pace(sp_pace_meter *meter, const std::string &name, double gpu)
        : meter(meter), mode(name == "eco" ? SP_PACE_ECO : name == "max" ? SP_PACE_MAX : SP_PACE_BALANCED),
          budget(sp_pace_budget(mode, 0)), lastGPU(gpu) {
        sp_pace_reset(meter);
    }

    void poll(double gpu) {
        sp_pace_sample sample{};
        if (!sp_pace_read(meter, std::max(0., gpu - lastGPU), &sample)) return;
        lastGPU = gpu;
        stats.observe(sample);
        pressure = sample.pressure;
        budget = sp_pace_budget(mode, pressure);
    }

    void checkpoint(double gpu) {
        if (elapsed(last) < .04) return;
        poll(gpu);
        if (budget < 1) {
            auto start = Clock::now();
            std::this_thread::sleep_for(std::chrono::duration<double>(
                std::min(elapsed(last), .1) * (1 / budget - 1)));
            wait += elapsed(start);
        }
        last = Clock::now();
    }

    int limit() const { return budget == 1 ? 4 : pressure ? 1 : 2; }

    NSDictionary *report() const {
        std::ostringstream out;
        out << "{\"mode\":\"" << (mode == SP_PACE_ECO ? "eco" : mode == SP_PACE_MAX ? "max" : "balanced")
            << "\",\"wait_ms\":" << wait * 1000;
        stats.write(out);
        out << '}';
        auto json = out.str();
        return [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:json.data() length:json.size()]
                                               options:0 error:nil];
    }
};

// Fit seconds per second of the longest fragment. Isolate native profiles from MLX.
class BatchPlanner {
    NSString *path;
    double seconds[5]{}, watts[5]{};

    static double read(id table, NSString *key) {
        if (![table isKindOfClass:NSDictionary.class]) return 0;
        id value = table[key];
        if (![value isKindOfClass:NSNumber.class]) return 0;
        double x = [value doubleValue];
        return std::isfinite(x) && x > 0 ? x : 0;
    }

public:
    BatchPlanner(NSString *cache, NSArray *identity) {
        NSData *data = [NSJSONSerialization dataWithJSONObject:identity options:0 error:nil];
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(data.bytes, (CC_LONG)data.length, hash);
        NSMutableString *key = [NSMutableString stringWithString:@"schedule-native-"];
        for (int i = 0; i < 10; ++i) [key appendFormat:@"%02x", hash[i]];
        path = [cache stringByAppendingPathComponent:[key stringByAppendingString:@".json"]];
        NSData *profile = [NSData dataWithContentsOfFile:path];
        if (!profile) return;
        id tables = [NSJSONSerialization JSONObjectWithData:profile options:0 error:nil];
        if (![tables isKindOfClass:NSDictionary.class]) return;
        for (int w : {1, 2, 4}) {
            seconds[w] = read(tables[@"seconds"], @(w).stringValue);
            watts[w] = read(tables[@"watts"], @(w).stringValue);
        }
    }

    int choose(const std::vector<std::string> &text, size_t cursor, int limit, bool adaptive) const {
        int n = int(std::min<size_t>(text.size() - cursor, limit));
        if (!adaptive || n < 2) return n >= 4 ? 4 : n >= 2 ? 2 : 1;
        double cost = seconds[1] ?: (seconds[2] ?: 1.) / std::sqrt(2.);
        double power = watts[1] ?: watts[2] ?: watts[4] ?: 1.;
        double score = 1 / (cost * std::sqrt(power));
        int best = 1, longest = 0, total = 0;
        for (int i = 0; i < n; ++i) {
            int units = speechUnits(text[cursor + i]);
            total += units;
            longest = std::max(longest, units);
            int width = i + 1;
            if (width != 2 && width != 4) continue;
            cost = seconds[width] ?: cost * std::sqrt(2.);
            power = watts[width] ?: power;
            double rate = total / (longest * cost * std::sqrt(power));
            if (rate > score) { best = width; score = rate; }
            if (!seconds[width]) break; // Probe only the next unknown width.
        }
        return best;
    }

    void observe(int width, double cost, double power) {
        auto update = [](double &mean, double x) {
            if (std::isfinite(x) && x > 0) mean = mean ? (mean + x) / 2 : x;
        };
        update(seconds[width], cost);
        update(watts[width], power);
    }

    void save() const {
        NSMutableDictionary *times = [NSMutableDictionary dictionary], *power = [NSMutableDictionary dictionary];
        for (int w : {1, 2, 4}) {
            if (seconds[w]) times[@(w).stringValue] = @(seconds[w]);
            if (watts[w]) power[@(w).stringValue] = @(watts[w]);
        }
        // An unwritable profiling cache must not discard a completed WAV.
        [NSFileManager.defaultManager createDirectoryAtPath:path.stringByDeletingLastPathComponent
                              withIntermediateDirectories:YES attributes:nil error:nil];
        NSData *data = [NSJSONSerialization dataWithJSONObject:@{@"seconds": times, @"watts": power}
                                                       options:0 error:nil];
        [data writeToFile:path atomically:YES];
    }
};

} // namespace ming
