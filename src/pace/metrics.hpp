#pragma once
#include "siliconpace/pace.h"
#include <algorithm>
#include <array>
#include <ostream>

namespace flash {
struct PaceStats {
    struct Mean {
        double sum=0,time=0;
        void add(double value,double dt) {
            if (value>=0) {sum+=value*dt;time+=dt;}
        }
        void write(std::ostream& out) const {
            if (time) out<<sum/time;
            else out<<"null";
        }
    };
    Mean watts,dcs,cpu,gpu,ane,own,process,foreground;
    size_t samples=0,pressured=0,front_samples=0,cpu_samples=0,gpu_samples=0,hot_samples=0;
    int thermal_peak=-1;
    std::array<size_t,17> slices{};
    void observe(const sp_pace_sample& s) {
        const auto dt=s.interval_s;
        watts.add(s.gpu_watts,dt);
        dcs.add(s.dcs_gbps,dt);
        cpu.add(s.cpu_dcs_gbps,dt);
        gpu.add(s.gpu_dcs_gbps,dt);
        ane.add(s.ane_dcs_gbps,dt);
        own.add(s.own_gpu_fraction,dt);
        process.add(s.process_cores,dt);
        foreground.add(s.foreground_cores,dt);
        thermal_peak=std::max(thermal_peak,int(s.thermal_state));
        ++samples;
        if (s.pressure) ++pressured;
        if (s.pressure&SP_PACE_FOREGROUND) ++front_samples;
        if (s.pressure&SP_PACE_CPU_DCS) ++cpu_samples;
        if (s.pressure&SP_PACE_GPU_DCS) ++gpu_samples;
        if (s.pressure&SP_PACE_THERMAL) ++hot_samples;
    }
    void write(std::ostream& out) const {
        out<<",\"samples\":"<<samples<<",\"pressure_samples\":"<<pressured
           <<",\"foreground_samples\":"<<front_samples<<",\"cpu_dcs_samples\":"<<cpu_samples
           <<",\"gpu_dcs_samples\":"<<gpu_samples<<",\"thermal_samples\":"<<hot_samples;
        out<<",\"thermal_peak\":";
        if (thermal_peak>=0) out<<thermal_peak;
        else out<<"null";
        out<<",\"gpu_watts\":";watts.write(out);
        out<<",\"dcs_gbps\":";dcs.write(out);
        out<<",\"cpu_dcs_gbps\":";cpu.write(out);
        out<<",\"gpu_dcs_gbps\":";gpu.write(out);
        out<<",\"ane_dcs_gbps\":";ane.write(out);
        out<<",\"own_gpu_fraction\":";own.write(out);
        out<<",\"process_cores\":";process.write(out);
        out<<",\"foreground_cores\":";foreground.write(out);
        out<<",\"decode_slices\":{";
        bool first=true;
        for (size_t i=1;i<slices.size();++i) if (slices[i]) {
            out<<(first ? "" : ",")<<'"'<<i<<"\":"<<slices[i];
            first=false;
        }
        out<<'}';
    }
};
}
