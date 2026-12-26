#pragma once
#include "siliconpace/pace.h"
#include <algorithm>

namespace siliconpace {
// Compare traffic with this run's own quiet CPU rate and busy GPU rate.
// A high GFX reading by itself is expected while submitting our own work.
class Pressure {
public:
    uint32_t update(const sp_pace_sample& s) {
        const double cpu=s.cpu_dcs_gbps,gpu=s.gpu_dcs_gbps;
        const bool light_cpu=s.process_cores>=0 && s.process_cores<.85;
        // A memory-heavy task can predate our first sample. Treat CPU dominance
        // as contention only while there is concurrent GPU work. Our own yield
        // can otherwise raise CPU's share even if its traffic is unchanged.
        const bool concurrent=s.own_gpu_fraction<0 ? gpu>s.dcs_gbps/8 : s.own_gpu_fraction>=.35;
        const bool dominant=concurrent && cpu>.6*s.dcs_gbps;
        const bool surge=cpu_base_>0 && cpu>2*cpu_base_ && cpu>.25*s.dcs_gbps;
        const bool cpu_busy=light_cpu && s.dcs_gbps>0 && (dominant || surge);
        // An isolated trough must not turn subsequent ordinary traffic into
        // contention. Learn new ambient loads slowly while yielding.
        if (light_cpu && cpu>0) {
            if (!cpu_base_) cpu_base_=cpu;
            else cpu_base_+=(cpu_busy ? .025 : .2)*(std::min(cpu,1.5*cpu_base_)-cpu_base_);
        }
        if (s.own_gpu_fraction>=.35 && gpu>0)
            gpu_peak_=std::max(gpu,gpu_peak_*.99);
        const bool gpu_busy=s.own_gpu_fraction>=0 && s.own_gpu_fraction<.18 &&
            gpu_peak_>0 && gpu>.6*gpu_peak_ && s.dcs_gbps>0 && gpu>.3*s.dcs_gbps;
        uint32_t flags=s.thermal_state>=2 ? SP_PACE_THERMAL : 0;
        if (foreground_.update(s.foreground_cores>=.5)) flags|=SP_PACE_FOREGROUND;
        if (cpu_.update(cpu_busy)) flags|=SP_PACE_CPU_DCS;
        if (gpu_.update(gpu_busy)) flags|=SP_PACE_GPU_DCS;
        return flags;
    }
private:
    // Require two consecutive high intervals, then three quiet ones to resume.
    struct Gate {
        bool on=false;
        int count=0;
        bool update(bool high) {
            if (high==on) count=0;
            else if (++count>=(on ? 3 : 2)) {on=high;count=0;}
            return on;
        }
    } foreground_,cpu_,gpu_;
    double cpu_base_=0,gpu_peak_=0;
};
}
