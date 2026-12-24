#!/usr/bin/env python3
"""Qualify the one-block Core ML export and the RMSNorm/SwiGLU stress models."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

from export_encoder_v2 import (
    BUCKET, EPS, HD, UP_SCALE, WIDTH, attend, convert_program, half, rms, rms_core, swiglu, wide,
)


def numeric_program(attention):
    t = 16
    inputs = [mb.TensorSpec(shape=(1, c, 1, w), dtype=types.fp32)
              for c, w in ((WIDTH, t), (4, t), (4, t), (4, t), (HD, t), (HD, t), (HD, t), (t, 1))]

    @mb.program(input_specs=inputs,
                opset_version=ct.target.macOS15)
    def program(rows, gate, up, initial, q, k, v, valid):
        gamma = np.linspace(0.5, 1.5, WIDTH, dtype=np.float16)
        norm = rms(half(rows), gamma, "stress_rms_half")
        # Keep the small FP32 inputs scaled through their producing projection and
        # first cast. Select before multiplying so unselected large rows stay finite.
        maximum = mb.reduce_max(x=mb.abs(x=rows), axes=[1], keep_dims=True)
        scale = mb.real_div(x=np.float32(128), y=mb.maximum(x=maximum, y=np.float32(0.125)))
        projected = mb.conv(x=half(mb.mul(x=rows, y=scale)),
                            weight=np.ones((WIDTH, 1, 1, 1), np.float16),
                            groups=WIDTH, name="stress_projection")
        scaled_norm = rms_core(projected, gamma, "stress_rms_scaled")
        product = swiglu(half(gate), half(mb.mul(x=up, y=np.float32(1 / UP_SCALE))), "stress_glu")
        weights = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], np.float16)
        down = mb.conv(x=product, weight=weights[:, :, None, None], name="stress_down")
        restored = mb.add(x=mb.mul(x=wide(down), y=np.float32(UP_SCALE)), y=np.float32(3.5))
        residual = mb.add(x=initial, y=mb.mul(x=restored, y=np.float32(0.5)))
        result = attend(half(q), half(k), half(v), mb.greater(x=valid, y=np.float32(0)), "stress_attention",
                        attention)
        return [mb.cast(x=norm, dtype="fp32", name="norm"),
                mb.cast(x=scaled_norm, dtype="fp32", name="norm_scaled"),
                mb.cast(x=product, dtype="fp32", name="product"),
                mb.identity(x=restored, name="restored"),
                mb.identity(x=residual, name="residual"),
                mb.cast(x=result, dtype="fp32", name="attention_output")]

    return program


def compiled(path):
    return ct.models.CompiledMLModel(str(path / "encoder-m3500.mlmodelc"), ct.ComputeUnit.CPU_AND_NE)


def predict(model, inputs):
    start = perf_counter()
    outputs = model.predict(inputs)
    return outputs, (perf_counter() - start) * 1000


def core_checks(path, attention):
    model = compiled(path)
    rng = np.random.default_rng(352)
    rows = np.zeros((1, WIDTH, 1, 16), np.float32)
    rows[..., 1] = 2**-24
    rows[..., 2] = -(2**-24)
    rows[..., 3] = np.sqrt(EPS)
    rows[..., 4] = -np.sqrt(EPS)
    rows[..., 5] = 1e-5
    rows[..., 6] = -1e-5
    rows[..., 7] = 1e4
    rows[..., 8] = rng.normal(0, 32, (1, WIDTH, 1))
    rows[:, 0, :, 9] = 1e4
    rows[:, 0, :, 10] = 1e-5
    rows[:, 0, :, 11] = 2**-24
    rows[:, 1, :, 11] = 0.5
    rows[:, 0, :, 12:15] = [0.12493896484375, 0.125, 0.1251220703125]
    rows[..., 15] = 65504
    gate_values = np.array([400, 400, 400, 400], np.float32)
    # Exercise exact cancellation and a nearby nonzero remainder on the half grid.
    up_values = np.array([300, -300, 300, -299.2], np.float32)
    gate, up = [np.broadcast_to(x.reshape(1, 4, 1, 1), (1, 4, 1, 16)).copy()
                for x in (gate_values, up_values)]
    initial = np.full_like(gate, 1.25)
    q, k, v = [rng.normal(0, 1, (1, HD, 1, 16)).astype(np.float32) for _ in range(3)]
    valid = (np.arange(16, dtype=np.float32) < 9).reshape(1, 16, 1, 1).astype(np.float32)
    result, ms = predict(model, dict(rows=rows, gate=gate, up=up, initial=initial, q=q, k=k, v=v, valid=valid))
    names = ("norm", "norm_scaled", "product", "restored", "residual", "attention_output")
    norm, norm_scaled, product, restored, residual, attention_out = (result[name] for name in names)

    rms_ref = rows * np.linspace(0.5, 1.5, WIDTH, dtype=np.float16)[None, :, None, None] / np.sqrt(
        np.mean(rows**2, axis=1, keepdims=True) + EPS)
    tolerance = 0.002 + 0.003 * np.abs(rms_ref)
    rms_rows = []
    for pos in range(rows.shape[-1]):
        delta_half = np.abs(norm[..., pos] - rms_ref[..., pos])
        delta_scaled = np.abs(norm_scaled[..., pos] - rms_ref[..., pos])
        rms_rows.append(dict(position=pos, input_absmax=float(np.max(np.abs(rows[..., pos]))),
                             half_max=float(delta_half.max()), scaled_max=float(delta_scaled.max()),
                             half_pass=bool(np.all(delta_half <= tolerance[..., pos])),
                             scaled_pass=bool(np.all(delta_scaled <= tolerance[..., pos]))))
    p = gate * up
    expected = np.stack([p[:, 0], p[:, 1], p[:, 0] + p[:, 1], p[:, 2] + p[:, 3]], axis=1) + 3.5
    swiglu_rows = {}
    for label, observed, reference in [
        ("scaled_product", product, p / UP_SCALE), ("restored", restored, expected),
        ("residual", residual, initial + 0.5 * expected),
    ]:
        error = np.abs(observed - reference)
        swiglu_rows[label] = dict(observed=observed[0, :, 0, 0].tolist(),
                                expected=reference[0, :, 0, 0].tolist(), max_delta=float(error.max()),
                                passed=bool(np.all(np.isfinite(observed)) and
                                            np.all(error <= 1 + 0.002 * np.abs(reference)) and
                                            np.array_equal(np.sign(observed), np.sign(reference))))
    scores = np.einsum("nchw,nwhu->nchu", k.transpose(0, 3, 2, 1), q) / np.sqrt(HD)
    scores[:, 9:] = -np.inf
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    attn_ref = np.einsum("nchw,nwhu->nchu", v, probs)
    max_attn = float(np.abs(attention_out - attn_ref).max())
    return dict(predict_ms=ms, attention_max_delta=max_attn, rms=rms_rows, swiglu=swiglu_rows,
                zero_exact=bool(np.all(norm[..., 0] == 0) and np.all(norm_scaled[..., 0] == 0)),
                attention_pass=bool(max_attn <= 0.005))


def shape_checks(path, reference, stem):
    candidate = compiled(path)
    control = compiled(reference)
    rng = np.random.default_rng(3500)
    fixtures = [("length", n) for n in (0, 1, 7, 8, 9, 17, 3199, 3200, 3201, 3499, 3500)]
    fixtures += [("silence", 3201), ("first_impulse", 17), ("boundary_impulse", 3499),
                 ("boundary_impulse", 3500)]
    results = []
    for name, n in fixtures:
        mel = np.zeros((1, BUCKET, 128), dtype=np.float32)
        if name == "length":
            mel[:, :n] = rng.normal(0, 0.3, (1, n, 128))
        if name in ("first_impulse", "boundary_impulse"):
            mel[0, 0, 0] = 1
        if name == "boundary_impulse":
            mel[0, n - 1, -1] = -1
        inputs = dict(mel=mel, valid_m=np.array([n], dtype=np.int32))
        encoded, candidate_ms = predict(candidate, inputs)
        output = encoded["encoded"]
        rows = (n + 7) // 8
        finite = bool(np.isfinite(output).all())
        padding = float(np.max(np.abs(output[:, rows:]), initial=0))
        if n < BUCKET:
            padded = mel.copy()
            padded[:, n:] = rng.normal(0, 2, (1, BUCKET - n, 128))
            changed, _ = predict(candidate, dict(inputs, mel=padded))
            padding_delta = float(np.abs(output - changed["encoded"]).max())
        else:
            padding_delta = 0
        row = dict(name=name, frames=n, valid_rows=rows, predict_ms=candidate_ms, finite=finite,
                   padding_max=padding, padding_invariance_delta=padding_delta)
        if n:
            baseline, control_ms = predict(control, inputs)
            delta = output[:, :rows] - baseline["stage_0" if stem else "encoded"][:, :rows]
            row.update(reference_ms=control_ms, rms_delta=float(np.sqrt(np.mean(delta**2))),
                       max_delta=float(np.abs(delta).max()))
        row["shape_mask_pass"] = bool(output.shape == (1, 438, WIDTH) and output.dtype == np.float32 and
                                      finite and padding == 0 and padding_delta == 0)
        row["within_full_encoder_delta_limits"] = (row.get("rms_delta", 0) <= 0.045 and
                                                  row.get("max_delta", 0) <= 1)
        row["passed"] = row["shape_mask_pass"] and (not stem or row["within_full_encoder_delta_limits"])
        results.append(row)
    return results


def benchmark(directory):
    start = perf_counter()
    model = compiled(directory)
    load_ms = (perf_counter() - start) * 1000
    rng = np.random.default_rng(3500)
    mel = rng.normal(0, 0.5, (1, BUCKET, 128)).astype(np.float32)
    predictions = []
    for n in (3410, 3010, 3350, 2280):
        result, ms = predict(model, dict(mel=mel, valid_m=np.array([n], dtype=np.int32)))
        output = result["encoded"]
        if not np.isfinite(output).all() or np.any(output[:, (n + 7) // 8:]):
            raise ValueError(f"invalid prediction at {n} frames")
        predictions.append(ms)
    return dict(load_ms=load_ms, predictions_ms=predictions, warm_p50_ms=float(np.median(predictions[1:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export-numeric", "numeric", "shape", "bench"])
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stem", action="store_true")
    parser.add_argument("--attention", default="einsum", choices=["einsum", "matmul"])
    args = parser.parse_args()
    if args.mode == "export-numeric":
        args.directory.mkdir(parents=True, exist_ok=True)
        package = args.directory / "encoder-m3500.mlpackage"
        convert_program(numeric_program(args.attention)).save(str(package))
        subprocess.run(["xcrun", "coremlcompiler", "compile", package, args.directory], check=True)
        return
    if args.mode == "numeric":
        result = core_checks(args.directory, args.attention)
    elif args.mode == "shape":
        result = shape_checks(args.directory, args.reference, args.stem)
    else:
        result = benchmark(args.directory)
    result_json = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result_json)
    else:
        print(result_json, end="")
    if args.mode == "shape":
        return 0 if all(row["passed"] for row in result) else 1
    if args.mode == "numeric":
        passed = result["zero_exact"] and result["attention_pass"] and all(
            row["scaled_pass"] and row["half_pass"] for row in result["rms"]) and all(
            row["passed"] for row in result["swiglu"].values())
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
