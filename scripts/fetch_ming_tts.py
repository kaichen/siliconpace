#!/usr/bin/env python3
"""Fetch the MIT-licensed Ming-3.0-tts Dense checkpoint via hf-mirror."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

REPO = "inclusionAI/Ming-3.0-tts-0.5B"
REVISION = "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9"
BASE_URL = f"https://hf-mirror.com/{REPO}/resolve/{REVISION}"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models/ming-3.0-tts-0.5b"

PACKED_REPO = "k41ch3n/Ming-3.0-tts-0.5B-MLX-PaceSpeech"
PACKED_REVISION = "e97735f46a9e4e431320ce3437de3509242e1854"
PACKED_SHA256 = {
    "q8": {
        "config.json": "65fcd7580b19d86c2aa14a434a269ec0765f9d3d15d9c52b5b1ddd51adbaa9bf",
        "model.safetensors": "ae8e139e03af713ee437091dfc52f6f139d482de6afc19f3a1cea9c96a36dd55",
    },
    "q4": {
        "config.json": "12a459a8ce236250489394fce540cb85626cd554bc70e165689404c4f1c214e0",
        "model.safetensors": "4fdf81a9fcfe93e0fb927b9a79b7a3d28400213c0d04f33bf79adbf6777c9a88",
    },
}

# LFS SHA-256 values and SHA-256 of the remaining Git blobs verified at REVISION.
SHA256 = {
    "LICENSE": "2872f1918dfc04fdeb7f5d66d8d1b773594c9375e7c8f7bda39780bb97ad4fba",
    "config.json": "2fb0767361b3cd3f41dc9392709fc23fe5b40a39f19d70a38d04acabe991822c",
    "tokenizer_config.json": "12d6162c815edef24f8606e65b60d43fe0d92b0a4e150a0db8fa01c523aaf36a",
    "special_tokens_map.json": "2c2ec51b9da5db654ac20de8310350d0c9c1a65918ae0181b80dacd2919b4fc3",
    "added_tokens.json": "34394b1e16d7da2db16618bd43a0f970902ade0075480bcd812fe62d559ec319",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "87d54ca3b44ea2f822ba39a0a45cb1b61644bd6606d9d3536dea75367bffb06d",
    "campplus.onnx": "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
    "model.safetensors": "45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c",
}


def verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}, expected {expected}")


def manifest(packed: str | None = None) -> tuple[dict[str, str], str]:
    files, base = SHA256, BASE_URL
    if packed is not None:
        if packed not in PACKED_SHA256:
            raise ValueError("Prequantized Ming requires q8 or q4")
        # Publish model.safetensors last so an interrupted download stays inactive.
        files = {name: sha for name, sha in SHA256.items()
                 if name not in ("campplus.onnx", "config.json", "model.safetensors")}
        files.update(PACKED_SHA256[packed])
        base = f"https://hf-mirror.com/{PACKED_REPO}/resolve/{PACKED_REVISION}/{packed}"
    return files, base


def fetch(directory: Path, verify_only: bool = False, *, packed: str | None = None) -> None:
    files, base = manifest(packed)
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        target = directory / name
        if verify_only or target.exists():
            verify(target, expected)
        else:
            print(f"Downloading {name} via hf-mirror.com", flush=True)
            with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}.") as tmp:
                subprocess.run([
                    "curl", "--disable", "--proto", "=https", "--fail", "--location",
                    "--silent", "--show-error", "--retry", "4", "--retry-all-errors",
                    "--connect-timeout", "20", "--speed-limit", "1", "--speed-time", "90",
                    "--output", tmp.name, f"{base}/{name}",
                ], check=True)
                verify(Path(tmp.name), expected)
                # Publish atomically without overwriting an existing model.
                os.link(tmp.name, target)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--verify-only", action="store_true", help="Check local files offline")
    args = parser.parse_args()
    try:
        fetch(args.output_dir, args.verify_only)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
