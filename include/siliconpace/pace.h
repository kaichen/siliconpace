#ifndef SILICONPACE_PACE_H
#define SILICONPACE_PACE_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sp_pace_meter sp_pace_meter;
enum sp_pace_mode { SP_PACE_BALANCED, SP_PACE_ECO, SP_PACE_MAX };
enum sp_pace_pressure {
    SP_PACE_FOREGROUND = 1,
    SP_PACE_CPU_DCS = 2,
    SP_PACE_GPU_DCS = 4,
    SP_PACE_THERMAL = 8
};

/* Negative measurements are unavailable. DCS rates are decimal GB/s (read + write).
   GPU energy and DCS are machine-wide. Pressure bits are hints, not PID attribution. */
typedef struct sp_pace_sample {
    double interval_s, gpu_watts;
    double dcs_gbps, cpu_dcs_gbps, gpu_dcs_gbps, ane_dcs_gbps;
    double process_cores, foreground_cores, own_gpu_fraction;
    int32_t thermal_state; /* 0 nominal, 1 fair, 2 serious, 3 critical */
    uint32_t pressure;
} sp_pace_sample;

/* One caller per meter. Creation takes the initial snapshot. */
#define SP_PACE_API __attribute__((visibility("default")))
SP_PACE_API sp_pace_meter* sp_pace_create(void);
/* Reuse the subscription for a new task. Drop idle time and previous pressure. */
SP_PACE_API void sp_pace_reset(sp_pace_meter* meter);
SP_PACE_API void sp_pace_destroy(sp_pace_meter* meter);
/* Returns 1 for a new interval (at most 10 Hz), otherwise 0 and leaves out unchanged.
   Pass cumulative GPU seconds since the last successful read, or -1 if unknown. */
SP_PACE_API int sp_pace_read(sp_pace_meter* meter, double own_gpu_seconds, sp_pace_sample* out);
/* Fraction of normal work time to retain. Thermal relief applies to all modes. */
SP_PACE_API double sp_pace_budget(enum sp_pace_mode mode, uint32_t pressure);
#undef SP_PACE_API

#ifdef __cplusplus
}
#endif
#endif
