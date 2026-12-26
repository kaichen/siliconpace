"""ctypes binding to SiliconPace's machine-wide sampler and work budget."""

import ctypes as ct
import os
from time import perf_counter, sleep

MODES = {"balanced": 0, "eco": 1, "max": 2}
SIGNALS = {"foreground": 1, "cpu_dcs": 2, "gpu_dcs": 4, "thermal": 8}
RATES = ("gpu_watts", "dcs_gbps", "cpu_dcs_gbps", "gpu_dcs_gbps", "ane_dcs_gbps",
         "process_cores", "foreground_cores", "own_gpu_fraction")


class Sample(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("interval_s", *RATES)] + [
        ("thermal_state", ct.c_int32), ("pressure", ct.c_uint32)
    ]


def load_library():
    path = os.environ.get("SILICONPACE_PACE_LIB")
    if not path:
        return None
    try:
        lib = ct.CDLL(path)
        lib.sp_pace_create.argtypes = []
        lib.sp_pace_create.restype = ct.c_void_p
        lib.sp_pace_reset.argtypes = [ct.c_void_p]
        lib.sp_pace_reset.restype = None
        lib.sp_pace_destroy.argtypes = [ct.c_void_p]
        lib.sp_pace_destroy.restype = None
        lib.sp_pace_read.argtypes = [ct.c_void_p, ct.c_double, ct.POINTER(Sample)]
        lib.sp_pace_read.restype = ct.c_int
        lib.sp_pace_budget.argtypes = [ct.c_int, ct.c_uint32]
        lib.sp_pace_budget.restype = ct.c_double
        return lib
    except (AttributeError, OSError):
        return None


class Pace:
    def __init__(self, mode):
        self.lib = load_library()
        self.meter = None
        self._clear(mode)

    def _clear(self, mode):
        self.mode = mode
        self.budget = (self.lib.sp_pace_budget(MODES[mode], 0)
                       if self.lib else (.8 if mode == "eco" else 1.))
        self.wait_s = 0.
        self.pressure = self.pressured = self.samples = 0
        self.peak = None
        self.counts = {name: 0 for name in SIGNALS}
        self.totals = {name: 0. for name in RATES}
        self.durations = self.totals.copy()

    def reset(self, mode):
        """Start a fresh request without rebuilding the IOReport subscription."""
        if self.meter:
            self.lib.sp_pace_reset(self.meter)
        self._clear(mode)
        self.last = perf_counter()

    def __enter__(self):
        if self.lib:
            self.meter = self.lib.sp_pace_create()
        self.last = perf_counter()
        return self

    def __exit__(self, *args):
        if self.meter:
            self.lib.sp_pace_destroy(self.meter)
            self.meter = None

    def poll(self):
        # MLX provides no per-command GPU timestamps here. Unknown time must
        # never be mistaken for an idle GPU in the external traffic detector.
        s = Sample()
        if not self.meter or not self.lib.sp_pace_read(self.meter, -1., ct.byref(s)):
            return
        self.samples += 1
        self.pressure = s.pressure
        self.pressured += bool(s.pressure)
        self.budget = self.lib.sp_pace_budget(MODES[self.mode], s.pressure)
        self.peak = max(self.peak or 0, s.thermal_state)
        for name, flag in SIGNALS.items():
            self.counts[name] += bool(s.pressure & flag)
        for name in RATES:
            value = getattr(s, name)
            if value >= 0:
                self.totals[name] += value * s.interval_s
                self.durations[name] += s.interval_s

    def checkpoint(self, pending=None):
        now = perf_counter()
        work = now - self.last
        if work < .04:
            return
        self.poll()
        if self.budget < 1:
            # A queued diffusion patch could consume the entire yield interval.
            # Wait only when the policy actually asks us to give up GPU time.
            if pending is not None:
                import mlx.core as mx
                mx.eval(pending)
            now = perf_counter()
            sleep(min(now - self.last, .1) * (1 / self.budget - 1))
            self.wait_s += perf_counter() - now
        self.last = perf_counter()

    def limit(self):
        if self.budget == 1:
            return 4
        return 1 if self.pressure else 2

    def power(self):
        return self.totals["gpu_watts"], self.durations["gpu_watts"]

    def report(self):
        return {
            "mode": self.mode, "samples": self.samples, "pressure_samples": self.pressured,
            "thermal_peak": self.peak, "wait_ms": 1000 * self.wait_s,
            **{name + "_samples": count for name, count in self.counts.items()},
            **{key: self.totals[key] / dt if dt else None for key, dt in self.durations.items()},
        }
