#!/usr/bin/env python3
"""Export the fixed Full Q8_0 encoder as a typed Core ML Program."""

import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import sys

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from convert_full_gguf import read_contract  # noqa: E402


class Weights:
    def __init__(self, mapping):
        self.mapping = mapping
        self.meta, _, self.offset, self.tensors = read_contract(mapping)

    def meta_value(self, field, kind):
        _, raw, _ = self.meta["cohere_transcribe_v2.encoder." + field]
        return struct.unpack("<" + kind, raw)[0]

    def weight(self, key, dtype=np.float32):
        shape, kind, offset = self.tensors[key]
        offset += self.offset
        count = math.prod(shape)
        if kind == 0:
            data = np.frombuffer(self.mapping, "<f4", count, offset)
        elif kind == 1:
            data = np.frombuffer(self.mapping, "<f2", count, offset)
        elif kind == 8 and shape[-1] % 32 == 0:
            block = np.dtype([("scale", "<f2"), ("quants", "i1", (32,))])
            blocks = np.frombuffer(self.mapping, block, count // 32, offset)
            data = (blocks["quants"].astype(np.float32) * blocks["scale"].astype(np.float32)[:, None]).reshape(shape)
        else:
            raise ValueError(f"unsupported tensor {key} type {kind}")
        return np.array(data.reshape(shape), dtype=dtype, order="C", copy=True)


def fixed_encoder(weights, bucket, layers, first=0, last=None):
    d = weights.meta_value("d_model", "I")
    h = weights.meta_value("n_heads", "I")
    hd = d // h
    theta = weights.meta_value("rope_theta", "f")
    eps = weights.meta_value("rms_norm_eps", "f")
    residual = weights.meta_value("ff_residual_scale", "f")
    widths = [bucket]
    for _ in range(3):
        widths.append((widths[-1] + 1) // 2)
    t = widths[-1]
    if (d, h, hd) != (1280, 8, 160) or eps != float(np.float32(2.44140625e-10)) or bucket != 3500:
        raise ValueError("expected the canonical Full encoder and m3500 profile")
    frequency = np.power(np.float32(theta), -2*np.arange(hd//2, dtype=np.float32)/hd)
    angles = np.arange(t, dtype=np.float32)[:, None] * frequency
    cosine = np.cos(angles)[None, None, :, :]
    sine = np.sin(angles)[None, None, :, :]
    squares_eps = np.float32(eps)
    w = weights.weight
    last = layers if last is None else last

    def fp32(x):
        return mb.cast(x=x, dtype="fp32")

    def fp16(x):
        return mb.cast(x=x, dtype="fp16")

    def norm(x, gamma, name):
        square = mb.mul(x=x, y=x)
        mean = mb.reduce_mean(x=square, axes=[-1], keep_dims=True)
        scale = mb.rsqrt(x=mb.add(x=mean, y=squares_eps), name=name+"_fp32_rsqrt")
        return mb.mul(x=mb.mul(x=x, y=scale), y=gamma)

    def linear(x, key, bias=None, narrow=False):
        name=key.replace(".", "_")
        y = mb.linear(x=x if narrow else fp16(x), weight=w(key, np.float16), name=name)
        y = fp32(y)
        return mb.add(x=y, y=w(bias)) if bias is not None else y

    def silu(x):
        return mb.mul(x=x, y=mb.sigmoid(x=x))

    def masked(x, mask):
        return mb.select(cond=mask, a=x, b=np.float32(0))

    def build(value, valid_m):
        counts = [valid_m]
        for _ in range(3):
            counts.append(mb.floor_div(x=mb.add(x=counts[-1], y=np.int32(1)), y=np.int32(2)))
        valid = mb.less(x=np.arange(t, dtype=np.int32), y=counts[-1])
        row_mask = mb.reshape(x=valid, shape=[1, t, 1])
        key_mask = mb.reshape(x=valid, shape=[1, 1, 1, t])
        x = value
        if first == 0:
            spatial = [mb.reshape(x=mb.less(x=np.arange(m, dtype=np.int32), y=count), shape=[1, 1, m, 1])
                       for m, count in zip(widths, counts)]
            x = mb.expand_dims(x=x, axes=[1])
            stage = 0
            for layer in (0, 2, 3, 5, 6):
                key = f"enc.pre.conv.{layer}"
                stride = 1 if layer in (3, 6) else 2
                kernel = w(key+".weight")
                group = kernel.shape[0] if layer in (2, 5) else 1
                x = mb.conv(x=x, weight=kernel, bias=w(key+".bias"), strides=[stride, stride],
                            groups=group, pad_type="custom", pad=[1]*4 if stride==2 else [0]*4)
                if layer in (0, 3, 6):
                    x = silu(x)
                stage += stride==2
                x = masked(x, spatial[stage])
            x = mb.reshape(x=mb.transpose(x=x, perm=[0, 2, 1, 3]), shape=[1, t, 4096])
            x = masked(linear(x, "enc.pre.out.weight", "enc.pre.out.bias"), row_mask)

        def feed(value, prefix):
            hidden = norm(value, w(prefix+"norm.weight"), prefix.replace(".", "_")+"norm")
            gate = linear(hidden, prefix+"gate.weight", prefix+"gate.bias")
            up = linear(hidden, prefix+"up.weight", prefix+"up.bias")
            product = mb.mul(x=silu(gate), y=up)
            maximum = mb.reduce_max(x=mb.abs(x=product), axes=[-1], keep_dims=True)
            scale = mb.maximum(x=np.float32(1), y=mb.mul(x=maximum, y=np.float32(1/16384)))
            down = linear(fp16(mb.real_div(x=product, y=scale)), prefix+"down.weight", narrow=True)
            wide = mb.add(x=mb.mul(x=down, y=scale), y=w(prefix+"down.bias"))
            return masked(mb.add(x=value, y=mb.mul(x=wide, y=np.float32(residual))), row_mask)

        def heads(tensor):
            return mb.transpose(x=mb.reshape(x=tensor, shape=[1, t, h, hd]), perm=[0, 2, 1, 3])

        def rope(value, gamma, name):
            normed = norm(value, gamma, name)
            left, right = mb.split(x=normed, num_splits=2, axis=-1)
            return mb.concat(values=[mb.sub(x=mb.mul(x=left, y=cosine), y=mb.mul(x=right, y=sine)),
                                     mb.add(x=mb.mul(x=left, y=sine), y=mb.mul(x=right, y=cosine))], axis=-1)

        for layer in range(first,last):
            b = f"enc.blk.{layer}."
            x = feed(x, b+"ff1.")
            hidden = norm(x, w(b+"attn.norm.weight"), f"attn_{layer}_norm")
            q = rope(heads(linear(hidden, b+"attn.q.weight")), w(b+"attn.q_norm.weight"), f"attn_{layer}_q")
            k = rope(heads(linear(hidden, b+"attn.k.weight")), w(b+"attn.k_norm.weight"), f"attn_{layer}_k")
            v = heads(linear(hidden, b+"attn.v.weight"))
            scores = mb.mul(x=fp32(mb.matmul(x=fp16(q), y=fp16(k), transpose_y=True)),
                            y=np.float32(1/math.sqrt(hd)))
            # Every supported input has a valid key. Invalid queries are masked after the projection.
            probs = mb.softmax(x=mb.select(cond=key_mask, a=scores, b=np.float32(-1e9)), axis=-1)
            attn = fp32(mb.matmul(x=fp16(probs), y=fp16(v)))
            attn = mb.reshape(x=mb.transpose(x=attn, perm=[0, 2, 1, 3]), shape=[1, t, d])
            x = masked(mb.add(x=x, y=linear(attn, b+"attn.out.weight", b+"attn.out.bias")), row_mask)

            hidden = norm(x, w(b+"conv.norm.weight"), f"conv_{layer}_norm")
            pw = linear(hidden, b+"conv.pw1.weight", b+"conv.pw1.bias")
            pw_value, pw_gate = mb.split(x=pw, axis=-1, num_splits=2)
            glu = masked(mb.mul(x=pw_value, y=mb.sigmoid(x=pw_gate)), row_mask)
            scale = (w(b+"conv.bn.weight") / np.sqrt(w(b+"conv.bn.var")+np.float32(1e-5)))
            folded_w = w(b+"conv.dw.weight") * scale[:, None, None]
            folded_bias = (w(b+"conv.dw.bias")-w(b+"conv.bn.mean"))*scale+w(b+"conv.bn.bias")
            conv = mb.conv(x=mb.transpose(x=glu, perm=[0, 2, 1]), weight=folded_w, bias=folded_bias,
                           groups=d, pad_type="custom", pad=[4, 4])
            conv = mb.transpose(x=silu(conv), perm=[0, 2, 1])
            x = masked(mb.add(x=x, y=linear(conv, b+"conv.pw2.weight", b+"conv.pw2.bias")), row_mask)
            x = feed(x, b+"ff2.")
        if last == layers:
            x = masked(norm(x, w("enc.out_norm.weight"), "encoder_final_norm"), row_mask)
        return mb.identity(x=x, name="encoded" if last == layers else f"stage_{last}")

    count_spec = mb.TensorSpec(shape=(1,), dtype=types.int32)
    if first == 0:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, bucket,128),dtype=types.fp32),count_spec],
                    opset_version=ct.target.macOS15)
        def program(mel, valid_m):
            return build(mel,valid_m)
    else:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1,t,d),dtype=types.fp32),count_spec],
                    opset_version=ct.target.macOS15)
        def program(rows, valid_m):
            return build(rows,valid_m)
    return program


def convert(weights, bucket, layers, stage_layers):
    stages = []
    for first in range(0,layers,stage_layers):
        program = fixed_encoder(weights,bucket,layers,first,min(first+stage_layers,layers))
        stage = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                           compute_precision=ct.precision.FLOAT32, skip_model_load=True)
        if first:
            spec = stage.get_spec()
            ct.utils.rename_feature(spec, "rows", f"stage_{first}", rename_outputs=False)
            stage = ct.models.MLModel(spec, weights_dir=stage.weights_dir, skip_model_load=True)
        stages.append(stage)
    return stages[0] if len(stages)==1 else ct.utils.make_pipeline(*stages, compute_units=ct.ComputeUnit.CPU_AND_NE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"models/cohere-transcribe-2-q8_0.gguf")
    parser.add_argument("--output", type=Path, default=ROOT/"build/coreml/full-q8_0")
    parser.add_argument("--bucket", type=int, choices=[3500], default=3500)
    parser.add_argument("--stage-layers",type=int,choices=[4,48],default=4,
                        help="Four-layer Core ML stages, or a monolithic precision control")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.model.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
            weights = Weights(data)
            layers = weights.meta_value("n_layers", "I")
            if layers != 48:
                raise ValueError("expected all 48 Full encoder layers")
            model = convert(weights,args.bucket,layers,args.stage_layers)
    model.short_description = "PaceTranscribe Cohere Transcribe 2 Full Q8_0-derived encoder (3500 Mel frames)"
    model.save(str(args.output/"encoder-m3500.mlpackage"))
    manifest = {"schema_version":1,"source_gguf_sha256":digest,"source_gguf_bytes":args.model.stat().st_size,
                "layers":layers,"mel_bucket":3500,"encoder_bucket":438,"width":1280,
                "max_layers_per_stage":args.stage_layers,
                "input":{"mel":[1,3500,128],"valid_m":[1],"dtype":["float32","int32"]},
                "output":{"encoded":[1,438,1280],"dtype":"float32","layout":"BTD","contiguous_strides":[560640,1280,1]},
                "mask":"zero invalid rows, valid-key-only attention","precision":"explicit float16 linear operands; float32 RMS, nonlinearities and residuals",
                "rms_norm_eps":2.44140625e-10,"swiglu_row_limit":16384,"minimum_deployment_target":"macOS15",
                "coremltools":ct.__version__,"numpy":np.__version__}
    (args.output/"encoder-m3500.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
