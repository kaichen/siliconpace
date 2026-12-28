"""Exercise channel mixing and content sniffing without an ASR model."""
from array import array
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


def decode(path):
    result = subprocess.run([sys.argv[1], "--decode-pcm", path], check=True,
                            env={**os.environ, "PATH": "/usr/bin:/bin"},
                            stdout=subprocess.PIPE, timeout=10)
    return array("h", result.stdout)


def check(path, channels, active, weight):
    rate = 48000
    tone = array("h", (round(12000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(rate)))
    samples = array("h", [0]) * (channels * rate)
    samples[active::channels] = tone
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", ""))
        f.writeframes(samples.tobytes())
    actual = decode(path)
    assert len(actual) == 16000, len(actual)
    rms = math.sqrt(sum(x * x for x in actual) / len(actual))
    assert abs(rms - 12000 * weight / math.sqrt(2)) < 5, (channels, active, rms)


with tempfile.TemporaryDirectory() as d:
    # Uploads do not carry a trusted file extension.
    upload = Path(d) / "upload"
    check(upload, 2, 1, 0.5)
    # Codec-level mono conversion can silently return all zeros even when
    # mixing an equivalent uncompressed file works.
    encoded = Path(d) / "stereo.caf"
    subprocess.run(["/usr/bin/afconvert", "-f", "caff", "-d", "opus@48000", upload, encoded],
                   check=True, timeout=10)
    signal = decode(encoded)
    assert 15800 <= len(signal) <= 16400 and max(signal) > 3000
    check(upload, 6, 2, math.sqrt(2) / (2 + 2 * math.sqrt(2)))
    check(upload, 6, 3, 0)
