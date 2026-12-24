"""Build a private Full encoder offline. The launcher holds the per-model lock."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def identity(model):
    stat = model.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def prepare(model, destination, executable):
    # The export also writes a large .mlpackage. Keep it and Core ML's
    # conversion scratch on the same volume and discard both after compilation.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
        scratch = Path(tmp)
        output = scratch / "export"
        original = identity(model)
        subprocess.run([
            sys.executable, "-E", "-s", "-B", str(Path(__file__).with_name("export_encoder_v2.py")),
            "--model", str(model), "--stages", "6", "--encoding", "w8-channel",
            "--compile", "--output", str(output),
        ], check=True, env={**os.environ, "TMPDIR": tmp})
        manifest = output / "encoder-m3500.json"
        metadata = json.loads(manifest.read_text())
        if metadata["source_gguf_sha256"] != destination.name or identity(model) != original:
            raise ValueError("GGUF changed during encoder preparation")

        # Core ML can specialize again when a compiled model changes location.
        # Load at its final path. The manifest is the atomic readiness marker.
        compiled = output / "encoder-m3500.mlmodelc"
        previous = scratch / "previous"
        if os.path.lexists(destination):
            destination.rename(previous)
        try:
            destination.mkdir()
            compiled.rename(destination / compiled.name)
            start = time.monotonic()
            subprocess.run([str(executable), "--preload-ane", str(destination)], check=True)
            print(f"Core ML load: {time.monotonic() - start:.3f}s", flush=True)
            manifest.rename(destination / manifest.name)
        except BaseException:
            if destination.exists():
                destination.rename(scratch / "failed")
            if os.path.lexists(previous):
                previous.rename(destination)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    if len(args.destination.name) != 64 or any(c not in "0123456789abcdef" for c in args.destination.name):
        parser.error("expected a cache key matching the model SHA-256")
    os.nice(10)
    started = time.monotonic()
    prepare(args.model, args.destination, args.executable)
    print(f"Ready in {time.monotonic() - started:.3f}s: {args.destination}", flush=True)
