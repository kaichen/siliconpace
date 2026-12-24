#!/usr/bin/env python3
"""Widen the Full MLX BF16 checkpoint to canonical CrispASR GGUF v3.

Requires NumPy. The canonical Full Q8_0 provides tokenizer, model metadata,
tensor names/shapes, and the two absent frontend tensors. All learned weights
come from the safetensors checkpoint.
"""

import argparse
import json
import math
import mmap
import os
import re
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FRONTEND = {"fe.window", "fe.mel_fb"}


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, count):
        end = self.pos + count
        if end > len(self.data):
            raise ValueError("truncated GGUF header")
        result = self.data[self.pos:end]
        self.pos = end
        return result

    def integer(self, width=8):
        return int.from_bytes(self.read(width), "little")

    def string(self):
        return self.read(self.integer()).decode()

    def skip_value(self, kind):
        if kind == 8:
            self.read(self.integer())
        elif kind == 9:
            item_kind, count = self.integer(4), self.integer()
            if item_kind == 8:
                for _ in range(count):
                    self.skip_value(8)
            else:
                self.read(WIDTHS[item_kind] * count)
        else:
            self.read(WIDTHS[kind])


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def read_contract(data):
    reader = Reader(data)
    if reader.read(4) != b"GGUF" or reader.integer(4) != 3:
        raise ValueError("expected GGUF v3")
    count, n_metadata = reader.integer(), reader.integer()
    metadata = {}
    for _ in range(n_metadata):
        start = reader.pos
        key, kind = reader.string(), reader.integer(4)
        payload = reader.pos
        reader.skip_value(kind)
        metadata[key] = (kind, data[payload:reader.pos], data[start:reader.pos])
    arch = Reader(metadata["general.architecture"][1]).string()
    if arch != "cohere-transcribe-v2":
        raise ValueError(f"unexpected reference architecture {arch!r}")
    alignment = int.from_bytes(metadata.get("general.alignment", (4, b"\x20"))[1], "little")
    if alignment < 1 or alignment & (alignment - 1):
        raise ValueError("invalid GGUF alignment")
    tensors = {}
    for _ in range(count):
        name, ndim = reader.string(), reader.integer(4)
        shape = tuple(reader.integer() for _ in range(ndim))[::-1]
        tensors[name] = (shape, reader.integer(4), reader.integer())
    if len(tensors) != count:
        raise ValueError("duplicate GGUF tensor name")
    return metadata, alignment, align(reader.pos, alignment), tensors


@dataclass(frozen=True)
class Tensor:
    name: str
    axes: tuple = ()
    squeeze: int | None = None


def tensor_mapping(header):
    result = {
        "enc.pre.out.weight": Tensor("model.encoder.subsampler.linear.weight"),
        "enc.pre.out.bias": Tensor("model.encoder.subsampler.linear.bias"),
        "enc.out_norm.weight": Tensor("model.encoder.out_norm.weight"),
        "enc.bridge.weight": Tensor("model.decoder.proj.weight"),
        "dec.emb.weight": Tensor("model.decoder.embed_tokens.weight"),
        "dec.out_norm.weight": Tensor("model.decoder.norm.weight"),
        "wb.enc_proj.weight": Tensor("word_boundary_head.encoder_projection.weight"),
        "wb.enc_proj.bias": Tensor("word_boundary_head.encoder_projection.bias"),
        "wb.mel_proj.weight": Tensor("word_boundary_head.mel_projection.weight", (0, 2, 1)),
        "wb.mel_proj.bias": Tensor("word_boundary_head.mel_projection.bias"),
        "wb.sub": Tensor("word_boundary_head.subframe_embeddings"),
        "wb.out.weight": Tensor("word_boundary_head.classifier.weight", squeeze=1),
        "wb.out.bias": Tensor("word_boundary_head.classifier.bias"),
    }
    enc_map = {"norm_conv": "conv.norm", "norm_self_att": "attn.norm",
               "norm_feed_forward1": "ff1.norm", "norm_feed_forward2": "ff2.norm"}
    dec_map = {"input_layernorm": "attn_norm", "post_attention_layernorm": "cross_norm",
               "final_layernorm": "ffn_norm"}
    for name in header:
        match = re.fullmatch(r"model\.encoder\.subsampler\.layers\.(\d+)\.(weight|bias)", name)
        if match:
            i, part = match.groups()
            result[f"enc.pre.conv.{i}.{part}"] = Tensor(name, (0, 3, 1, 2) if part == "weight" else ())
            continue
        match = re.fullmatch(r"model\.encoder\.layers\.(\d+)\.(.+)\.([^.]+)", name)
        if match:
            i, layer, part = match.groups()
            axes, squeeze = (), None
            if layer in enc_map:
                field = enc_map[layer]
            elif layer.startswith("feed_forward"):
                branch, proj = layer.removeprefix("feed_forward").split(".")
                field = f'ff{branch}.{proj.removesuffix("_proj")}'
            elif layer.startswith("self_attn."):
                proj = layer.split(".")[1].removesuffix("_proj")
                field = "attn." + ("out" if proj == "o" else proj)
            elif layer == "conv.norm":
                field, part = "conv.bn", part.removeprefix("running_")
            elif layer == "conv.depthwise_conv":
                field = "conv.dw"
                if part == "weight":
                    axes = (0, 2, 1)
            elif layer in ("conv.pointwise_conv1", "conv.pointwise_conv2"):
                field = "conv.pw" + layer[-1]
                if part == "weight":
                    squeeze = 1
            else:
                raise ValueError(f"unmapped encoder tensor {name}")
            result[f"enc.blk.{i}.{field}.{part}"] = Tensor(name, axes, squeeze)
            continue
        match = re.fullmatch(r"model\.decoder\.layers\.(\d+)\.(.+)\.weight", name)
        if match:
            i, layer = match.groups()
            if layer in dec_map:
                field = dec_map[layer]
            else:
                parent, child = layer.split(".")
                field = {"self_attn": "attn", "encoder_attn": "cross", "mlp": "ffn"}[parent]
                field += "_" + child.removesuffix("_proj")
            result[f"dec.blk.{i}.{field}.weight"] = Tensor(name)
            continue
        match = re.fullmatch(r"word_timestamp_head\.\d+\.(weight|bias)", name)
        if match:
            part = match[1]
            result[f"ctc.{part}"] = Tensor(name, squeeze=1 if part == "weight" else None)
            continue
        match = re.fullmatch(r"word_boundary_head\.blocks\.(\d+)\.(conv|norm|pointwise_conv)\.(weight|bias)", name)
        if match:
            i, layer, part = match.groups()
            field = "pw" if layer == "pointwise_conv" else layer
            axes = (0, 2, 1) if layer == "conv" and part == "weight" else ()
            squeeze = 1 if field == "pw" and part == "weight" else None
            result[f"wb.blk.{i}.{field}.{part}"] = Tensor(name, axes, squeeze)
    return result


def read_tensor(data, origin, info, spec):
    start, end = info["data_offsets"]
    count = math.prod(info["shape"])
    dtype = {"BF16": "<u2", "F32": "<f4"}[info["dtype"]]
    if end-start != count*np.dtype(dtype).itemsize or not 0 <= start <= end <= len(data)-origin:
        raise ValueError(f"invalid safetensors offsets for {spec.name}")
    value = np.frombuffer(data, dtype=dtype, count=count, offset=origin+start).reshape(info["shape"])
    if dtype == "<u2":
        value = (value.astype(np.uint32) << 16).view(np.float32)
    if spec.axes:
        value = value.transpose(spec.axes)
    if spec.squeeze is not None:
        value = value.squeeze(spec.squeeze)
    return np.array(value, dtype="<f4", copy=True, order="C")


def audit(reference, offset, kind, value):
    if kind == 0:
        return np.frombuffer(reference, "<f4", count=value.size, offset=offset).reshape(value.shape)
    if kind == 1:
        return np.frombuffer(reference, "<f2", count=value.size, offset=offset).astype("f4").reshape(value.shape)
    if kind == 8:
        block = np.dtype([("scale", "<f2"), ("values", "i1", 32)])
        q = np.frombuffer(reference, block, count=value.size//32, offset=offset)
        return (q["scale"].astype("f4")[:, None]*q["values"]).reshape(value.shape)
    raise ValueError(f"unexpected canonical weight type {kind}")


def convert(args, source, reference):
    size = struct.unpack("<Q", source[:8])[0]
    header = json.loads(source[8:8+size])
    if header.pop("__metadata__", {}).get("format") != "mlx":
        raise ValueError("expected an MLX safetensors checkpoint")
    config = json.loads((args.model_dir/"config.json").read_text())
    if not config["tie_word_embeddings"] or config["vocab_size"] != 16384:
        raise ValueError("expected the Full checkpoint with the tied 16,384-token head")
    mapping = tensor_mapping(header)
    metadata, alignment, body, tensors = read_contract(reference)
    if set(mapping) | FRONTEND != tensors.keys() or {item.name for item in mapping.values()} != header.keys():
        raise ValueError(f"tensor contract mismatch: canonical={sorted(tensors.keys()-mapping.keys()-FRONTEND)[:10]}, "
                         f"extra={sorted(mapping.keys()-tensors.keys())[:10]}, "
                         f"unmapped MLX={sorted(header.keys()-{v.name for v in mapping.values()})[:10]}")
    test_names = ("enc.pre.out.weight", "enc.pre.conv.0.weight", "enc.blk.0.ff1.gate.weight",
                  "enc.blk.0.ff1.down.weight", "enc.blk.0.conv.bn.var", "enc.out_norm.weight",
                  "enc.bridge.weight", "dec.emb.weight", "dec.blk.0.attn_q.weight",
                  "dec.blk.0.ffn_down.weight", "wb.mel_proj.weight", "ctc.weight")
    for name in test_names:
        shape, kind, offset = tensors[name]
        spec = mapping[name]
        value = read_tensor(source, 8+size, header[spec.name], spec)
        if value.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {value.shape}")
        expected = audit(reference, body+offset, kind, value)
        base = max(float(np.linalg.norm(expected)), 1e-35)
        error = float(np.linalg.norm(expected-value))/base
        print(f"audit {name} relative_l2={error:.8g}", flush=True)
        if not error < 0.025:
            raise ValueError(f"{name}: source values disagree with canonical reference")
    if args.audit_only:
        return
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw))+raw

    keys = {key: entry[2] for key, entry in metadata.items() if key != "general.quantization_version"}
    keys["general.file_type"] = string("general.file_type")+struct.pack("<II", 4, 0)
    offset = 0
    with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix=args.output.name+".", delete=False) as file:
        staged = Path(file.name)
        try:
            file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(keys)))
            for encoded in keys.values():
                file.write(encoded)
            for name, (shape, _, _) in tensors.items():
                file.write(string(name))
                file.write(struct.pack("<I", len(shape)))
                file.write(struct.pack("<"+"Q"*len(shape), *shape[::-1]))
                file.write(struct.pack("<IQ", 0, offset))
                offset += align(math.prod(shape)*4, alignment)
            file.write(b"\0"*(align(file.tell(), alignment)-file.tell()))
            for name, (shape, kind, rel) in tensors.items():
                count = math.prod(shape)*4
                if name in FRONTEND:
                    if kind != 0 or body+rel+count > len(reference):
                        raise ValueError(f"{name}: expected F32 canonical frontend")
                    file.write(reference[body+rel:body+rel+count])
                else:
                    spec = mapping[name]
                    value = read_tensor(source, 8+size, header[spec.name], spec)
                    if value.shape != shape or not np.isfinite(value).all():
                        raise ValueError(f"{name}: invalid shape or nonfinite source values")
                    file.write(memoryview(value).cast("B"))
                file.write(b"\0"*(align(count, alignment)-count))
            file.flush()
            os.replace(staged, args.output)
        finally:
            staged.unlink(missing_ok=True)
    print(f"wrote {len(tensors)} F32 tensors to {args.output} ({args.output.stat().st_size} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/cohere-transcribe-2-bf16"))
    parser.add_argument("--reference", type=Path, default=Path("models/cohere-transcribe-2-q8_0.gguf"))
    parser.add_argument("--output", type=Path, default=Path("models/cohere-transcribe-2-f32.gguf"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    with (args.model_dir/"model.safetensors").open("rb") as source, args.reference.open("rb") as reference:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as src:
            with mmap.mmap(reference.fileno(), 0, access=mmap.ACCESS_READ) as ref:
                convert(args, src, ref)


if __name__ == "__main__":
    main()
