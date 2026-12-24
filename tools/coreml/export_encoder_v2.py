#!/usr/bin/env python3
"""Export the Cohere Transcribe 2 Full Conformer as channel-first Core ML stages."""

import argparse
from functools import partial
import hashlib
import json
import math
import mmap
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

from export_encoder import ROOT, Weights as V1Weights, fixed_encoder

BUCKET = 3500
WIDTH = 1280
HEADS = 8
HD = WIDTH // HEADS
EPS = np.float32(2.44140625e-10)
UP_SCALE = 8
f16 = np.float16
f32 = np.float32


class Weights(V1Weights):
    def weight(self, key, dtype=np.float32):
        shape, kind, offset = self.tensors[key]
        if kind not in (2, 11):
            return super().weight(key, dtype)
        values, size = (32, 18) if kind == 2 else (256, 110)
        if shape[-1] % values:
            raise ValueError(f"{key}: invalid quantized row width {shape[-1]}")
        blocks = np.frombuffer(self.mapping, np.uint8, math.prod(shape) // values * size,
                               self.offset + offset).reshape(-1, size)
        if kind == 2:
            scale = blocks[:, :2].copy().view("<f2").astype(f32)
            codes = blocks[:, 2:]
            quants = np.concatenate([codes & 15, codes >> 4], axis=1).astype(np.int8) - 8
            data = scale * quants
        else:
            group = np.arange(16)
            low = (blocks[:, 96 + (group & 7)] >> (4 * (group >> 3))) & 15
            high = (blocks[:, 104 + (group & 3)] >> (2 * (group >> 2))) & 3
            scale = blocks[:, 108:110].copy().view("<f2").astype(f32)
            scales = scale * ((low | (high << 4)).astype(np.int8) - 32)
            j = np.arange(256)
            bit = j >> 5
            low_code = (blocks[:, 32 + 32 * (j >> 7) + (j & 31)] >> (2 * (bit & 3))) & 3
            high_mask = (blocks[:, j & 31] & (1 << bit)) != 0
            data = scales[:, j >> 4] * (low_code.astype(np.int8) - 4 * (~high_mask))
        return np.array(data.reshape(shape), dtype=dtype, order="C")


def half(x):
    return mb.cast(x=x, dtype="fp16")


def wide(x):
    return mb.cast(x=x, dtype="fp32")


def name_of(key):
    return key.replace(".", "_")


def silu(x, name):
    return mb.mul(x=x, y=mb.sigmoid(x=x, name=name + "_sigmoid"), name=name)


def rms_core(z, gamma, name):
    # The channel reduction retains a wide accumulator on the qualified
    # lowering. A reciprocal-channel convolution accumulates less accurately.
    channels = z.shape[1]
    squares = mb.square(x=z, name=name + "_square")
    variance = mb.reduce_mean(x=squares, axes=[1], keep_dims=True, name=name + "_mean")
    root = mb.sqrt(x=mb.add(x=variance, y=f16(EPS * 1024**2)), name=name + "_sqrt")
    return mb.mul(x=mb.real_div(x=z, y=root), y=gamma.reshape(1, channels, 1, 1), name=name)


def rms(x, gamma, name, scaling="absmax"):
    # z = 1024*x on small rows. The exponent is adjusted by 128/maxabs
    # on large rows. The power-of-two control scales the maximum to
    # [64, 128]. Either way the rounded mean is >= 64²/C (C <= 1280).
    # Both the true stabilizer and this upper bound are below half an ULP
    # of that mean. Keeping one constant avoids a second precision branch.
    maximum = mb.reduce_max(x=mb.abs(x=x), axes=[1], keep_dims=True, name=name + "_absmax")
    if scaling == "power2":
        exponents = np.arange(-3, 16)
        thresholds = np.exp2(exponents).astype(f16)[None, :, None, None]
        scales = np.exp2(6 - exponents).astype(f16)[None, :, None, None]
        eligible = mb.select(cond=mb.greater(x=maximum, y=thresholds), a=scales, b=f16(1024))
        scale = mb.reduce_min(x=eligible, axes=[1], keep_dims=True, name=name + "_scale")
    else:
        denominator = mb.maximum(x=maximum, y=f16(0.125))
        scale = mb.real_div(x=f16(128), y=denominator, name=name + "_scale")
    return rms_core(mb.mul(x=x, y=scale, name=name + "_scaled"), gamma, name)


def swiglu(gate, scaled_up, name):
    return mb.mul(x=silu(gate, name + "_silu"), y=scaled_up, name=name + "_scaled_product")


def swiglu_input_scale(w, prefix):
    # Each projection row is bounded by its gamma-weighted L2 norm times
    # sqrt(model width), plus its bias. SiLU cannot exceed |gate|.
    gamma = w(prefix + "norm.weight", f16).astype(f32)
    bounds = []
    for role in ("gate", "up"):
        matrix = w(prefix + role + ".weight", f16).astype(f32)
        bias = w(prefix + role + ".bias", f16).astype(f32)
        bounds.append(np.linalg.norm(matrix * gamma, axis=1) * math.sqrt(WIDTH) + np.abs(bias))
    peak = float(np.max(bounds[0] * bounds[1]))
    # Guard for half projection, activation and RMS rounding.
    return 2**max(0, math.ceil(math.log2(max(1, peak / 16000))))


def contracting(left, right, name, kind):
    if kind != "matmul":
        return mb.einsum(values=(left, right), equation="nchw,nwhu->nchu", name=name)
    result = mb.matmul(x=mb.transpose(x=left, perm=[0, 2, 1, 3]),
                       y=mb.transpose(x=right, perm=[0, 2, 1, 3]), name=name)
    return mb.transpose(x=result, perm=[0, 2, 1, 3])


def attend(q, k, v, key_mask, name, kind):
    kt = mb.transpose(x=k, perm=[0, 3, 2, 1], name=name + "_kt")
    tile = {"tile32": 32, "tile64": 64}.get(kind, q.shape[-1])
    outputs = []
    for start in range(0, q.shape[-1], tile):
        label = f"{name}_{start}"
        queries = q if tile >= q.shape[-1] else mb.slice_by_index(
            x=q, begin=[0, 0, 0, start], end=[1, HD, 1, min(start + tile, q.shape[-1])])
        logits = contracting(kt, queries, label + "_qk", kind)
        scores = mb.mul(x=logits, y=f16(1 / math.sqrt(HD)), name=label + "_scale")
        valid_scores = mb.select(cond=key_mask, a=scores, b=f16(-65504), name=label + "_valid")
        maximum = mb.reduce_max(x=valid_scores, axes=[1], keep_dims=True, name=label + "_valid_max")
        centered = mb.sub(x=scores, y=maximum, name=label + "_centered")
        masked = mb.select(cond=key_mask, a=centered, b=f16(-10000), name=label + "_mask")
        probs = mb.softmax(x=masked, axis=1, name=label + "_softmax")
        outputs.append(contracting(v, probs, label + "_pv", kind))
    return outputs[0] if len(outputs) == 1 else mb.concat(values=outputs, axis=3, name=name)


def masks(valid_m, widths):
    valid_m = mb.minimum(x=mb.maximum(x=valid_m, y=np.int32(0)), y=np.int32(widths[0]))
    # ceil(valid_m/2**i) == 1 + floor((valid_m-1)/2**i). A position is
    # valid iff its first contributing stride coordinate is below valid_m.
    rows = [mb.less(x=(np.arange(t, dtype=np.int32) << i).reshape(1, 1, 1, t), y=valid_m,
                    name=f"valid_rows_s{i}") for i, t in enumerate(widths)]
    # Direct callers can supply zero. Keep a dummy key so softmax stays
    # defined. The row mask still clears every output for that request.
    keys = mb.less(x=(np.arange(widths[-1], dtype=np.int32) * 8).reshape(1, -1, 1, 1),
                   y=mb.maximum(x=valid_m, y=np.int32(1)), name="valid_keys")
    return rows, keys


def masked(x, valid, name):
    return mb.select(cond=valid, a=x, b=f32(0) if x.dtype == types.fp32 else f16(0), name=name)


def fixed_encoder_v2(weights, layers, first, last, *, attention="einsum",
                     boundary="fp16", fused=True, stem_only=False, scaling="absmax",
                     fp32_stem=False, fp32_residual=False, bounded_swiglu=False):
    meta = weights.meta_value
    if (meta("d_model", "I"), meta("n_heads", "I"), meta("n_layers", "I"),
        meta("rms_norm_eps", "f"), meta("ff_residual_scale", "f")) != (WIDTH, HEADS, 48, float(EPS), 0.5):
        raise ValueError("expected the Cohere Transcribe 2 Full encoder")
    widths = [(BUCKET + (1 << i) - 1) >> i for i in range(4)]
    t = widths[-1]
    positions = np.arange(t, dtype=f32)
    angles = np.power(f32(meta("rope_theta", "f")), -2 * np.arange(HD // 2, dtype=f32) / HD)
    angles = angles[:, None] * positions
    cosine, sine = (fn(angles).astype(f16)[None, :, None, :] for fn in (np.cos, np.sin))
    w = weights.weight

    def linear(x, key, bias=None, scale=1):
        kernel = (w(key) / scale).astype(f16)
        offset = (w(bias) / scale).astype(f16) if bias else None
        return mb.conv(x=x, weight=kernel[:, :, None, None], bias=offset, name=name_of(key))

    def stem(mel, row_masks):
        x = mb.expand_dims(x=mb.transpose(x=mel, perm=[0, 2, 1]), axes=[1])
        x = masked(x if fp32_stem else half(x), row_masks[0], "stem_input_mask")
        dtype = f32 if fp32_stem else f16
        stage = 0
        for layer in (0, 2, 3, 5, 6):
            key = f"enc.pre.conv.{layer}"
            stride = 1 if layer in (3, 6) else 2
            kernel = w(key + ".weight", dtype).swapaxes(-2, -1).copy()
            group = kernel.shape[0] if layer in (2, 5) else 1
            x = mb.conv(x=x, weight=kernel, bias=w(key + ".bias", dtype), strides=[stride, stride],
                        groups=group, pad_type="custom", pad=[1] * 4 if stride == 2 else [0] * 4,
                        name=name_of(key))
            if layer in (0, 3, 6):
                x = silu(x, name_of(key) + "_silu")
            stage += stride == 2
            x = masked(x, row_masks[stage], f"stem_{layer}_mask")
        x = mb.reshape(x=x, shape=[1, 4096, 1, t])
        if fp32_stem or fp32_residual:
            x = linear(half(x) if fp32_stem else x, "enc.pre.out.weight")
            x = mb.add(x=wide(x), y=w("enc.pre.out.bias")[None, :, None, None])
            if not fp32_residual:
                x = half(x)
        else:
            x = linear(x, "enc.pre.out.weight", "enc.pre.out.bias")
        return masked(x, row_masks[-1], "stem_out_mask")

    def build(value, valid_m):
        row_masks, keys = masks(valid_m, widths)
        rows = row_masks[-1]
        x = value
        if first == 0:
            x = stem(value, row_masks)
        elif boundary == "fp32" and not fp32_residual:
            x = half(value)

        def normalize(value, key, label):
            value = half(value) if fp32_residual else value
            return rms(value, w(key, f16), label, scaling)

        def project_residual(residual, activation, key, bias, label):
            if fp32_residual:
                projected = wide(linear(activation, key))
                projected = mb.add(x=projected, y=w(bias)[None, :, None, None])
            else:
                projected = linear(activation, key, bias)
            return masked(mb.add(x=residual, y=projected), rows, label)

        def feed(value, prefix):
            label = name_of(prefix)
            hidden = normalize(value, prefix + "norm.weight", label + "norm")
            gate = linear(hidden, prefix + "gate.weight", prefix + "gate.bias")
            up_scale = swiglu_input_scale(w, prefix) if bounded_swiglu else UP_SCALE
            up = linear(hidden, prefix + "up.weight", prefix + "up.bias", up_scale)
            product = swiglu(gate, up, label + "swiglu")
            down = linear(product, prefix + "down.weight")
            if fp32_residual:
                restored = mb.mul(x=wide(down), y=f32(up_scale))
                restored = mb.add(x=restored, y=w(prefix + "down.bias")[None, :, None, None])
                combined = mb.add(x=value, y=mb.mul(x=restored, y=f32(0.5)), name=label + "wide_residual")
                return masked(combined, rows, label + "mask")

            # Keep the down projection and residual sum scaled until the
            # final addition. Restore the unbiased down result and apply
            # its original bias using the fixed Macaron factor of 1/2.
            scaled_bias = (w(prefix + "down.bias") / up_scale).astype(f16)[None, :, None, None]
            scaled_down = mb.add(x=down, y=scaled_bias)
            combined = mb.add(x=mb.mul(x=value, y=f16(1 / up_scale)),
                              y=mb.mul(x=scaled_down, y=f16(0.5)), name=label + "scaled_residual")
            return masked(mb.mul(x=combined, y=f16(up_scale)), rows, label + "mask")

        def rope(value, gamma, name):
            x = rms(value, gamma, name + "_norm", scaling)
            left, right = mb.split(x=x, num_splits=2, axis=1, name=name + "_split")
            real = mb.sub(x=mb.mul(x=left, y=cosine), y=mb.mul(x=right, y=sine))
            imag = mb.add(x=mb.mul(x=left, y=sine), y=mb.mul(x=right, y=cosine))
            return mb.concat(values=(real, imag), axis=1, name=name + "_rope")

        for layer in range(first, 0 if stem_only else last):
            prefix = f"enc.blk.{layer}."
            label = name_of(prefix)
            x = feed(x, prefix + "ff1.")
            hidden = normalize(x, prefix + "attn.norm.weight", label + "attn_norm")
            if fused:
                matrix = np.concatenate([w(prefix + "attn." + role + ".weight", f16) for role in "qkv"])
                qkv = mb.conv(x=hidden, weight=matrix[:, :, None, None], name=label + "attn_qkv_weight")
                q, k, v = mb.split(x=qkv, num_splits=3, axis=1, name=label + "attn_qkv_split")
            else:
                q, k, v = (linear(hidden, prefix + "attn." + role + ".weight") for role in "qkv")
            q_heads, k_heads, v_heads = (mb.split(x=vectors, num_splits=HEADS, axis=1)
                                        for vectors in (q, k, v))
            q_gamma, k_gamma = (w(prefix + f"attn.{role}_norm.weight", f16) for role in "qk")
            heads = []
            for h, (q, k, v) in enumerate(zip(q_heads, k_heads, v_heads)):
                head = f"{label}attn_h{h}"
                q = rope(q, q_gamma, head + "_q")
                k = rope(k, k_gamma, head + "_k")
                heads.append(masked(attend(q, k, v, keys, head, attention), rows, head + "_query_mask"))
            x = project_residual(x, mb.concat(values=heads, axis=1), prefix + "attn.out.weight",
                                 prefix + "attn.out.bias", label + "attn_out_mask")

            hidden = normalize(x, prefix + "conv.norm.weight", label + "conv_norm")
            pw = linear(hidden, prefix + "conv.pw1.weight", prefix + "conv.pw1.bias")
            a, b = mb.split(x=pw, num_splits=2, axis=1)
            glu = mb.mul(x=a, y=mb.sigmoid(x=b), name=label + "conv_glu")
            glu = masked(glu, rows, label + "conv_glu_mask")
            scale = w(prefix + "conv.bn.weight") / np.sqrt(w(prefix + "conv.bn.var") + f32(1e-5))
            dw = w(prefix + "conv.dw.weight") * scale[:, None, None]
            bias = (w(prefix + "conv.dw.bias") - w(prefix + "conv.bn.mean")) * scale + w(prefix + "conv.bn.bias")
            conv = mb.conv(x=glu, weight=dw[:, :, None, :].astype(f16), bias=bias.astype(f16),
                           groups=WIDTH, pad_type="custom", pad=[0, 0, 4, 4], name=label + "conv_dw")
            conv = silu(conv, label + "conv_silu")
            x = project_residual(x, conv, prefix + "conv.pw2.weight", prefix + "conv.pw2.bias",
                                 label + "conv_out_mask")
            x = feed(x, prefix + "ff2.")
        if last == layers:
            if not stem_only:
                x = masked(normalize(x, "enc.out_norm.weight", "encoder_final_norm"), rows, "encoded_mask")
            x = mb.transpose(x=mb.squeeze(x=x, axes=[2]), perm=[0, 2, 1])
            return mb.cast(x=x, dtype="fp32", name="encoded")
        output = wide(x) if boundary == "fp32" and not fp32_residual else x
        return mb.identity(x=output, name=f"stage_{last}")

    count_spec = mb.TensorSpec(shape=(1,), dtype=types.int32)
    if first == 0:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, BUCKET, 128), dtype=types.fp32), count_spec],
                    opset_version=ct.target.macOS15)
        def program(mel, valid_m):
            return build(mel, valid_m)
    else:
        dtype = types.fp32 if boundary == "fp32" else types.fp16
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, WIDTH, 1, t), dtype=dtype), count_spec],
                    opset_version=ct.target.macOS15)
        def program(rows, valid_m):
            return build(rows, valid_m)
    return program


def convert_program(program):
    return ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT32, skip_model_load=True)


def compress(stage, program, encoding):
    opt = ct.optimize.coreml
    config = opt.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype=np.int8, weight_threshold=0,
        granularity="per_channel" if encoding == "w8-channel" else "per_block",
        **({"block_size": 32} if encoding == "w8-block32" else {}),
    )
    eligible = {}
    for op in program.functions["main"].operations:
        if op.op_type == "conv" and op.weight.shape[2:] == (1, 1) and min(op.weight.shape[:2]) >= 1024:
            eligible[op.name] = config
    return opt.linear_quantize_weights(stage, config=opt.OptimizationConfig(op_name_configs=eligible))


def export(weights, args):
    stages = []
    for index in range(args.stages):
        first = index * args.layers // args.stages
        last = (index + 1) * args.layers // args.stages
        print(f"Building stage {index + 1}/{args.stages}, layer range [{first}, {last})", flush=True)
        if args.probe in ("v1", "stem-v1"):
            program = fixed_encoder(weights, BUCKET, args.layers, last=0 if args.probe == "stem-v1" else None)
        else:
            program = fixed_encoder_v2(weights, args.layers, first, last, attention=args.attention,
                                       boundary=args.boundary, fused=not args.separate_qkv,
                                       stem_only=args.probe == "stem", scaling=args.rms_scaling,
                                       fp32_stem=args.fp32_stem, fp32_residual=args.fp32_residual,
                                       bounded_swiglu=args.bounded_swiglu)
        stage = convert_program(program)
        if args.encoding != "fp16":
            stage = compress(stage, program, args.encoding)
        if first:
            spec = stage.get_spec()
            ct.utils.rename_feature(spec, "rows", f"stage_{first}", rename_outputs=False)
            stage = ct.models.MLModel(spec, weights_dir=stage.weights_dir, skip_model_load=True)
        stages.append(stage)
    if len(stages) == 1:
        return stages[0]
    # coremltools 9.0 exposes no skip_model_load option on make_pipeline.
    # Its final MLModel construction can use the same offline mode as convert.
    offline_model = partial(ct.models.MLModel, skip_model_load=True)
    with patch.object(ct.models, "MLModel", offline_model):
        return ct.utils.make_pipeline(*stages, compute_units=ct.ComputeUnit.CPU_ONLY)


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def compiled_identity(directory):
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            entries.append({"path": str(path.relative_to(directory)), "bytes": path.stat().st_size,
                            "sha256": file_sha256(path)})
    fingerprint = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"tree_sha256": fingerprint, "bytes": sum(row["bytes"] for row in entries),
            "weight_bytes": sum(row["bytes"] for row in entries if Path(row["path"]).parent.name == "weights" and row["path"].endswith(".bin")),
            "files": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/cohere-transcribe-2-q8_0.gguf")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=[1, 48], default=48)
    parser.add_argument("--stages", type=int, choices=[1, 2, 4, 6, 12], default=1)
    parser.add_argument("--attention", choices=["einsum", "matmul", "tile32", "tile64"], default="einsum")
    parser.add_argument("--boundary", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--rms-scaling", choices=["absmax", "power2"], default="absmax")
    parser.add_argument("--fp32-stem", action="store_true")
    parser.add_argument("--fp32-residual", action="store_true")
    parser.add_argument("--bounded-swiglu", action="store_true",
                        help="Use per-layer Cauchy bounds to choose the minimum safe power-of-two scale")
    parser.add_argument("--encoding", choices=["fp16", "w8-channel", "w8-block32"], default="fp16")
    parser.add_argument("--separate-qkv", action="store_true")
    parser.add_argument("--probe", choices=["stem", "v1", "stem-v1"])
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.layers % args.stages or (args.probe and args.layers != 1):
        parser.error("stages must divide layers, and probes require one layer")
    if args.fp32_residual and args.boundary != "fp32":
        parser.error("FP32 residuals require FP32 stage boundaries")
    args.output.mkdir(parents=True, exist_ok=True)
    package = args.output / "encoder-m3500.mlpackage"
    compiled = args.output / "encoder-m3500.mlmodelc"
    manifest_path = args.output / "encoder-m3500.json"
    if any(path.exists() for path in (package, compiled, manifest_path)):
        parser.error("choose a new output directory")
    start = perf_counter()
    digest = file_sha256(args.model)
    with args.model.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = export(Weights(data), args)
    model.short_description = "PaceTranscribe Cohere Transcribe 2 Full encoder, m3500"
    model.save(str(package))
    export_s = perf_counter() - start
    manifest = {
        "schema_version": 1, "source_gguf_sha256": digest,
        "source_gguf_bytes": args.model.stat().st_size, "source_gguf": str(args.model.resolve()),
        "layers": args.layers, "mel_bucket": BUCKET, "encoder_bucket": 438, "width": WIDTH,
        "stages": args.stages, "max_layers_per_stage": args.layers // args.stages,
        "stage_ids": [f"model{i}" for i in range(args.stages)] if args.stages > 1 else ["main"],
        "input": {"mel": [1, 3500, 128], "valid_m": [1], "dtype": ["float32", "int32"]},
        "output": {"encoded": [1, 438, 1280], "dtype": "float32", "layout": "BTD",
                   "contiguous_strides": [560640, 1280, 1]},
        "attention": args.attention, "stage_boundary": args.boundary, "weight_encoding": args.encoding,
        "fused_qkv": not args.separate_qkv, "probe": args.probe, "rms_norm_eps": float(EPS),
        "rms_scaling": args.rms_scaling, "swiglu_up_scale": "per-layer" if args.bounded_swiglu else UP_SCALE,
        "fp32_stem": args.fp32_stem, "fp32_residual": args.fp32_residual,
        "minimum_deployment_target": "macOS15", "coremltools": ct.__version__, "numpy": np.__version__,
        "export_s": export_s,
    }
    if args.compile:
        start = perf_counter()
        subprocess.run(["xcrun", "coremlcompiler", "compile", package, args.output], check=True)
        manifest["compile_s"] = perf_counter() - start
        manifest["compiled"] = compiled_identity(compiled)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
