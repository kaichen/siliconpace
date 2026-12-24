#!/usr/bin/env python3
"""Capture Core ML placement, encoder deltas, and forced-prefix Metal logits."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/tests/ane_encoder_check")
    parser.add_argument("--model", type=Path, default=ROOT/"models/cohere-transcribe-2-q8_0.gguf")
    parser.add_argument("--model-dir", type=Path, default=ROOT/"build/coreml/full-q8_0")
    parser.add_argument("--audio", type=Path, default=ROOT/"data/zh_2m.wav")
    parser.add_argument("--output", type=Path, default=ROOT/"runs/phase3")
    plan_mode = parser.add_mutually_exclusive_group()
    plan_mode.add_argument("--reuse-plan", action="store_true", help="Reuse the existing compute-plan capture in --output")
    plan_mode.add_argument("--fixtures-only", action="store_true", help="Run fixture predictions without loading a separate plan")
    gate_mode = parser.add_mutually_exclusive_group()
    gate_mode.add_argument("--phase5-gates", action="store_true",
                           help="Also enforce the Phase 5 encoder and logit error limits")
    gate_mode.add_argument("--invariants-only", action="store_true",
                           help="Require finite fixtures and exact zero padding; report argmax as a diagnostic")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors = {}
    plan_path = args.output/"compute-plan-m3500.json"
    if args.reuse_plan:
        json.loads(plan_path.read_text())
    elif not args.fixtures_only:
        with (args.output/"compute-plan-m3500.stderr.log").open("w") as err:
            plan_run = subprocess.run(
                [args.binary, "--plan-only", args.model_dir], text=True, stdout=subprocess.PIPE, stderr=err
            )
        if plan_run.returncode:
            errors["compute_plan"] = plan_run.returncode
        else:
            plan = json.loads(plan_run.stdout)
            kinds = Counter((op["preferred"], op["op"]) for op in plan["operations"])
            costs = defaultdict(float)
            for op in plan["operations"]:
                if op["cost"] is not None:
                    costs[op["preferred"]] += op["cost"]
            plan["estimated_cost_by_device"] = dict(costs)
            plan["preferred_device_by_operation"] = [
                {"device": device, "op": op, "count": count} for (device, op), count in sorted(kinds.items())
            ]
            write(plan_path, plan)
    with (args.output/"encoder-check.stderr.log").open("w") as err, \
         (args.output/"encoder-check.jsonl").open("w") as out:
        checks = subprocess.run([args.binary, args.model, args.model_dir, args.audio], stdout=out, stderr=err)
    if checks.returncode:
        errors["fixture_process"] = checks.returncode
    rows = [json.loads(line) for line in (args.output/"encoder-check.jsonl").read_text().splitlines()]
    fixtures = [row for row in rows if "frames" in row]
    finite_fields = (
        "encoder_rms_delta", "encoder_max_delta", "prompt_logit_rms_delta", "prompt_logit_max_delta",
        "forced_logit_rms_delta", "forced_logit_max_delta",
    )
    invariants_pass = len(fixtures) == 6 and all(
        row["padded_absmax"] == 0 and all(math.isfinite(row[field]) for field in finite_fields)
        for row in fixtures
    )
    checks_pass = invariants_pass and (args.invariants_only or all(
        row["prompt_argmax"][0] == row["prompt_argmax"][1]
        and row["forced_argmax"][0] == row["forced_argmax"][1] for row in fixtures
    ))
    limit_failures = []
    if args.phase5_gates:
        for row in fixtures:
            speech = row["name"] == "speech_first_chunk"
            limits = {
                "encoder_rms_delta": 0.005 if speech else 0.045,
                "encoder_max_delta": 1.0,
                "prompt_logit_max_delta": 0.16 if speech else 0.25,
                "forced_logit_max_delta": 0.16 if speech else 0.25,
            }
            for metric, limit in limits.items():
                measured = row[metric]
                if not math.isfinite(measured) or measured > limit:
                    limit_failures.append({"name": row["name"], "metric": metric,
                                           "measured": measured, "limit": limit})
    checks_pass = checks_pass and not limit_failures
    write(args.output/"encoder-check.json", {
        "status": "pass" if checks_pass and not errors else "fail",
        "gate": "invariants" if args.invariants_only else "phase5" if args.phase5_gates else "argmax",
        "errors": errors, "load": next((row for row in rows if "coreml_load_ms" in row), None),
        "fixtures": fixtures, "limit_failures": limit_failures,
    })
    return 0 if checks_pass and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
