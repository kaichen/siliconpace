#!/usr/bin/env python3
"""Measure fresh subprocesses with macOS /usr/bin/time -l and write JSON."""

import argparse
import json
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

TIME_FIELDS = {
    "bsd_time_real_s": (r"^\s*([\d.]+)\s+real\s+[\d.]+\s+user", float),
    "maximum_resident_set_size_bytes": (r"^\s*(\d+)\s+maximum resident set size\s*$", int),
    "peak_memory_footprint_bytes": (r"^\s*(\d+)\s+peak memory footprint\s*$", int),
}


def read_time_fields(stderr):
    fields = {}
    for key, (pattern, cast) in TIME_FIELDS.items():
        matches = re.findall(pattern, stderr, flags=re.MULTILINE)
        fields[key] = cast(matches[-1]) if matches else None
    return fields


def probe(command, log_dir, label):
    if not command:
        return None
    stdout_path=log_dir / f"{label}.clock.json"
    stderr_path=log_dir / f"{label}.clock.stderr.log"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
    result=json.loads(stdout_path.read_text())
    if result["gpu_ms_median"] <= 0:
        raise ValueError(f"invalid GPU elapsed time in {stdout_path}")
    return result


def aggregate(samples):
    walls=[s["wall_s"] for s in samples]
    return {
        "completed_runs": len(samples),
        "wall_s": {"median": statistics.median(walls), "min": min(walls), "max": max(walls)} if walls else None,
        "maximum_resident_set_size_bytes": max((s["maximum_resident_set_size_bytes"] for s in samples), default=None),
        "peak_memory_footprint_bytes": max((s["peak_memory_footprint_bytes"] for s in samples), default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, help="Number of warm samples (default: 3)")
    parser.add_argument("--output", required=True, type=Path, help="JSON summary path")
    parser.add_argument("--log-dir", type=Path, help="Raw logs directory (defaults to OUTPUT + .logs)")
    parser.add_argument("--against", help="Second command as a shell-quoted string, executed without a shell in ABBA order")
    parser.add_argument("--cold", action="store_true", help="Record one extra fresh process per variant before warm samples")
    parser.add_argument("--clock-model", type=Path, help="Full Q8_0 model for the fixed GEMM clock-rate proxy")
    parser.add_argument("--clock-binary", type=Path,
                        default=Path(__file__).resolve().parents[1] / "build/tests/bench_kernels")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Binary and arguments after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.runs < 0 or (args.runs == 0 and not args.cold):
        parser.error("provide a command and at least one cold or warm sample")
    commands = {"A": command}
    if args.against is not None:
        try:
            commands["B"] = shlex.split(args.against)
        except ValueError as exc:
            parser.error(str(exc))
        if not commands["B"]:
            parser.error("--against requires a command")
    probe_command=[str(args.clock_binary), str(args.clock_model), "--clock-probe"] if args.clock_model else None

    log_dir = args.log_dir or args.output.with_name(args.output.name + ".logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    error = None
    timed_commands = {v: ["/usr/bin/time", "-l", *parts] for v,parts in commands.items()}
    variants = "ABBA" if "B" in commands else "A"
    warm_counts = dict.fromkeys(commands,0)
    order = [(v,"cold",0) for v in commands] if args.cold else []
    while any(n<args.runs for n in warm_counts.values()):
        for variant in variants:
            if warm_counts[variant]<args.runs:
                warm_counts[variant]+=1
                order.append((variant,"warm",warm_counts[variant]))
    for variant, phase, index in order:
        sample_name = f"warm-{index:02d}" if phase=="warm" else "cold"
        label = f"{variant}-{sample_name}" if "B" in commands else sample_name
        timed_command = [arg.replace("{sample}",label).replace("{run}",str(index)) for arg in timed_commands[variant]]
        stdout_log = log_dir / f"{label}.stdout.log"
        stderr_log = log_dir / f"{label}.stderr.log"
        try:
            before = probe(probe_command,log_dir,f"{label}.pre")
            with stdout_log.open("wb") as stdout, stderr_log.open("wb") as stderr:
                start = time.perf_counter()
                process = subprocess.run(timed_command, stdout=stdout, stderr=stderr, check=False)
                wall = time.perf_counter() - start
            after = probe(probe_command,log_dir,f"{label}.post")
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            error=f"{label}: benchmark/probe failed: {exc}"
            break
        fields = read_time_fields(stderr_log.read_text(encoding="utf-8", errors="replace"))
        samples.append({
            "run": index, "phase":phase, "variant":variant, "returncode": process.returncode, "wall_s": wall, **fields,
            "clock_pre":before,"clock_post":after,
            "clock_post_over_pre":before["gpu_ms_median"]/after["gpu_ms_median"] if before else None,
            "stdout_log": str(stdout_log), "stderr_log": str(stderr_log),
        })
        if process.returncode or None in fields.values():
            reason = f"exit {process.returncode}" if process.returncode else "missing /usr/bin/time -l fields"
            error = f"Run {index}: {reason}. See {stderr_log}."
            break

    passed = [s for s in samples if not s["returncode"] and s["phase"]=="warm"
              and all(s[key] is not None for key in TIME_FIELDS)]
    summary = {
        "command": timed_commands["A"], "commands":timed_commands,"cwd": str(Path.cwd()), "requested_runs": args.runs,
        "runs": samples, "error": error, "clock_probe_command":probe_command, "ordering":variants,
        **aggregate([s for s in passed if s["variant"]=="A"]),
        "variants":{v:aggregate([s for s in passed if s["variant"]==v]) for v in commands},
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
