#!/usr/bin/env python3
"""Serialize heavy M2 Max GPU/MPS benchmarks across parallel worker tracks."""

import fcntl
import os
import subprocess
import sys

LOCK_PATH = os.environ.get("FLASHASR_GPU_LOCK", "/tmp/flashasr_gpu.lock")


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print("usage: with_gpu_lock.py -- <command> [args...]", file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            proc = subprocess.run(argv)
            return proc.returncode
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())
