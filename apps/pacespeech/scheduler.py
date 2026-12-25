"""Learn the cost of batching real fragments for this device and weight layout."""

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


def gpu_meter():
    """Return a machine-wide GPU power sampler, or a timing-only fallback."""
    path = os.environ.get("PACESPEECH_POWER_LIB")
    if path:
        try:
            poll = ctypes.CDLL(path).pacespeech_gpu_watts
            poll.argtypes = []
            poll.restype = ctypes.c_double
            return poll
        except (OSError, AttributeError):
            pass
    return lambda: 0.0


def speech_units(text: str) -> int:
    """Count Latin words, phonetic tags and individual CJK characters."""
    return max(1, len(re.findall(r"\[[^\]]+\]|[a-zA-ZÀ-ÿ]+|\w", text)))


class BatchPlanner:
    WIDTHS = (1, 2, 4)

    def __init__(self, cache_dir: Path, *, device: str, model: dict, steps: int, compiled: bool):
        identity = [2, device, model["precision"], model["weight_bytes"],
                    model["quantized_layers"], steps, compiled]
        if model.get("vae_q8_layers"):
            identity.append(model["vae_q8_layers"])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        self.path = cache_dir / f"schedule-{key}.json"
        self.seconds = {}
        self.watts = {}
        try:
            data = json.loads(self.path.read_text())
            for name, table in (("seconds", self.seconds), ("watts", self.watts)):
                for width in self.WIDTHS:
                    value = float(data.get(name, {}).get(str(width), 0))
                    if math.isfinite(value) and value > 0:
                        table[width] = value
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def choose(self, pending: list[str], limit: str = "auto") -> int:
        if len(pending) < 2:
            return len(pending)
        if limit != "auto":
            return max(w for w in self.WIDTHS if w <= min(len(pending), int(limit)))
        lengths = [speech_units(text) for text in pending[:self.WIDTHS[-1]]]
        # Each batch runs until its longest row stops. For an unseen width,
        # interpolate between perfect scaling and no speedup on a log scale.
        cost = self.seconds.get(1, self.seconds.get(2, 1.0) / math.sqrt(2))
        power = self.watts.get(1, self.watts.get(2, self.watts.get(4, 1.0)))
        best, score = 1, 1 / (cost * math.sqrt(power))
        for width in self.WIDTHS[1:]:
            if width > len(lengths):
                break
            cost = self.seconds.get(width, cost * math.sqrt(2))
            power = self.watts.get(width, power)
            group = lengths[:width]
            # Maximize throughput / sqrt(watts), equivalent to minimizing
            # energy × delay per unit of speech. Missing power cancels out.
            rate = sum(group) / (max(group) * cost * math.sqrt(power))
            if rate > score:
                best, score = width, rate
            if width not in self.seconds:
                break
        return best

    def observe(self, width: int, elapsed: float, longest_s: float, watts: float) -> None:
        for table, value in ((self.seconds, elapsed / longest_s), (self.watts, watts)):
            if math.isfinite(value) and value > 0:
                table[width] = (table.get(width, value) + value) / 2

    def save(self) -> None:
        try:
            self.path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=self.path.parent) as tmp:
                staged = Path(tmp) / self.path.name
                staged.write_text(json.dumps({"seconds": self.seconds, "watts": self.watts}))
                staged.replace(self.path)
        except OSError:
            # A read-only profiling cache must not discard a completed WAV.
            pass
