"""Exercise the dylib through the standalone Python binding without MLX or weights."""

import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ming_reference.pace import Pace

os.environ["SILICONPACE_PACE_LIB"] = sys.argv[1]
with Pace("eco") as pace:
    assert pace.meter and pace.budget < 1
    time.sleep(.12)
    pace.poll()
    data = pace.report()
    assert data["samples"] == 1 and data["thermal_peak"] in range(4)
    assert data["own_gpu_fraction"] is None
    assert data["process_cores"] is None or data["process_cores"] >= 0
    assert data["gpu_watts"] is None or data["gpu_watts"] >= 0
    assert data["dcs_gbps"] is None or data["dcs_gbps"] >= 0
assert pace.meter is None
