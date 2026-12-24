#pragma once
#include <algorithm>
#include <cstddef>

namespace flash {
struct MarginalInput {
    double remaining,delivery_ms,metal_ms,decode_left_ms,tail_ms,interference_ms;
    std::size_t pending;
};

struct MarginalPlan {
    std::size_t count;
    double ane_left_ms,gpu_left_ms,gain_ms;
};

inline MarginalPlan marginal_plan(const MarginalInput& in) {
    const double ane=in.remaining*in.delivery_ms;
    const double headroom=ane+in.tail_ms-in.decode_left_ms;
    const double saving=in.delivery_ms-in.interference_ms;
    if (!in.pending || headroom<=0 || saving<=0) return {0,ane,in.decode_left_ms,0};

    // All segments still decode. The gain is limited by both ANE time saved
    // and GPU headroom left. Compare the integers either side of their crossing.
    const auto gain=[&](std::size_t k) {
        return std::min(k*saving,headroom-k*in.metal_ms);
    };
    const double crossing=headroom/(saving+in.metal_ms);
    auto count=crossing>=in.pending ? in.pending : std::size_t(crossing);
    if (count<in.pending && gain(count+1)>gain(count)) ++count;
    return {count,ane-count*saving,in.decode_left_ms+count*in.metal_ms,gain(count)};
}
}
