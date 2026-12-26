"""Offline MLX loading and weight-only quantization for Ming-3.0 Dense."""

from collections import Counter, defaultdict
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_audio.tts.models.bailingmm import Model
from transformers import Qwen2Tokenizer


_SCHEMES = {
    "bf16": "Original BF16 weights and FP32 rotary frequencies",
    "q8": "Affine Q8 blocks and text embedding, BF16 projections and heads",
    "q4": "Affine Q4 interior text layers, VAE Q4/Q8 by sampled reconstruction MSE, Q8 text boundaries, embedding and acoustic blocks, BF16 projections and heads",
}
_GROUP_SIZE = 64
_SAMPLE_ROWS = 128
_DECODER = "audio.decoder.decoder.layers."


def _plan(model, precision):
    # The initial boundary allocation sets the Q8 budget for each decoder role.
    stacks = {
        "model.model": model.model.model,
        "audio.decoder.decoder": model.audio.decoder.decoder,
    }
    plan = {}
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Embedding)) or module.weight.shape[-1] % _GROUP_SIZE:
            continue
        stack, _, suffix = name.partition(".layers.")
        if stack in stacks and suffix:
            index = int(suffix.split(".", 1)[0])
            interior = 2 <= index < len(stacks[stack].layers) - 2
            plan[name] = 4 if precision == "q4" and interior else 8
        elif name == "model.model.embed_tokens" or name.startswith(
            ("linear_proj_audio.blocks.", "flowloss.cfm.model.blocks.")
        ):
            plan[name] = 8
    return plan


def _allocate_decoder(model, plan, packed=None):
    """Protect the largest Q4 errors within each equal-cost projection group."""
    groups = defaultdict(list)
    scores = {}
    for name, layer in model.named_modules():
        if name not in plan or not name.startswith(_DECODER):
            continue
        role = name.removeprefix(_DECODER).split(".", 1)[1]
        w = layer.weight
        groups[role, w.shape].append(name)
        if packed is not None:
            continue
        stride = max(1, w.shape[0] // _SAMPLE_ROWS)
        rows = w[stride // 2::stride][:_SAMPLE_ROWS]
        q = mx.quantize(rows, group_size=_GROUP_SIZE, bits=4)
        restored = mx.dequantize(*q, group_size=_GROUP_SIZE, bits=4)
        scores[name] = mx.mean(mx.square(rows.astype(mx.float32) - restored.astype(mx.float32)))

    if scores:
        mx.eval(scores)
    for (_, shape), names in groups.items():
        budget = sum(plan[k] == 8 for k in names)
        if packed is None:
            protected = sorted(names, key=lambda k: scores[k].item(), reverse=True)[:budget]
        else:
            # The uint32 row width is the plan. No sidecar or BF16 read on hits.
            protected = [k for k in names if packed[k + ".weight"].shape[-1] * 4 == shape[-1]]
            if len(protected) != budget:
                raise ValueError("Invalid VAE Q8 budget in Ming cache")
        for k in names:
            plan[k] = 8 if k in protected else 4


def _stamp(path):
    # Detect replacements and in-place edits without rereading gigabytes on hits.
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _load_original(model, source):
    # MLX loads safetensors lazily. Discard reference-only tensors before eval.
    weights = model.sanitize({
        name: value for name, value in mx.load(str(source)).items()
        if not name.startswith("audio.encoder.")
    })
    model.load_weights(list(weights.items()), strict=True)


def _apply_plan(model, precision, plan, packed_weights):
    def predicate(name, layer):
        if name in plan:
            return {"bits": plan[name], "group_size": _GROUP_SIZE, "mode": "affine"}
        return False

    if precision == "q4":
        _allocate_decoder(model, plan, packed_weights)
    # A published bundle and a local cache hit share the same MLX layout.
    nn.quantize(model, class_predicate=predicate)
    if packed_weights is not None:
        model.load_weights(list(packed_weights.items()), strict=True)


def _packed(model, source, config, precision, cache_dir, plan):
    stamp = _stamp(source)
    identity = [2, version("mlx"), version("mlx-audio"), str(source), stamp, config,
                precision, "affine", _GROUP_SIZE, plan]
    if precision == "q4":
        identity.extend(["vae-mse-v1", _SAMPLE_ROWS])
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"ming-{precision}-{key}.safetensors"
    # The lock doubles as a publication receipt. A crash between rename and
    # receipt update leaves an untrusted entry, rebuilt by the next caller.
    with target.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        if stamp != _stamp(source):
            raise ValueError("Ming checkpoint changed while waiting for cache")
        hit = target.is_file() and lock.read() == json.dumps(_stamp(target))
        if not hit:
            _load_original(model, source)
        _apply_plan(model, precision, plan, mx.load(str(target)) if hit else None)
        if not hit:
            with TemporaryDirectory(dir=cache_dir) as tmp:
                packed = Path(tmp) / target.name
                model.save_weights(str(packed))
                if stamp != _stamp(source):
                    raise ValueError("Ming checkpoint changed during quantization")
                packed.replace(target)
                lock.truncate(0)
                lock.write(json.dumps(_stamp(target)))
    return target, hit


def load_ming(model_dir: Path, precision: str, cache_dir: Path):
    """Return one ready-to-run native model and JSON-serializable loading metrics."""
    if precision not in _SCHEMES:
        raise ValueError(f"Unknown Ming precision: {precision}")
    root = Path(model_dir).resolve(strict=True)
    source = root / "model.safetensors"
    config = json.loads((root / "config.json").read_text())
    if not isinstance(config, dict) or config.get("model_type") != "dense":
        raise ValueError(f"Expected a Ming-3.0 Dense checkpoint in {root}")
    bundle = config.get("siliconpace")
    if bundle is not None:
        if not isinstance(bundle, dict) or bundle.get("format") != "ming-mlx-v1":
            raise ValueError("Unsupported PaceSpeech checkpoint format")
        if precision == "bf16" or bundle.get("precision") != precision:
            raise ValueError(f"Expected a {precision} checkpoint in {root}")
    model = Model(config)
    if not model.ming3:
        raise ValueError("Expected a Ming-3.0 Dense checkpoint")

    # The encoder is only used for reference audio. Remove its lazy placeholders
    # before strict loading, quantization and cache publication.
    omitted = len(tree_flatten(model.audio.encoder.parameters()))
    del model.audio.encoder
    plan, target, hit = {}, None, False
    if precision == "bf16":
        _load_original(model, source)
    else:
        plan = _plan(model, precision)
        if bundle is not None:
            _apply_plan(model, precision, plan, mx.load(str(source)))
        else:
            target, hit = _packed(model, source, config, precision, Path(cache_dir), plan)
    model.eval()
    weights = tree_flatten(model.parameters())
    mx.eval([w for _, w in weights])
    # The upstream hook also converts campplus.onnx for speaker extraction.
    # Built-in voices and natural-language instructions only need the tokenizer.
    model.tokenizer = Qwen2Tokenizer.from_pretrained(
        str(root), local_files_only=True
    )
    modules = {}
    vae_q8 = defaultdict(list)
    for name, bits in plan.items():
        if precision == "q4" and bits == 8 and name.startswith(_DECODER):
            index, role = name.removeprefix(_DECODER).split(".", 1)
            vae_q8[role].append(int(index))
        group = name.split(".layers.")[0].split(".blocks.")[0]
        modules.setdefault(group, Counter())[str(bits)] += 1
    return model, {
        "precision": precision,
        "scheme": _SCHEMES[precision] + ", excluding reference audio encoder",
        "excluded_tensors": {"audio.encoder": omitted},
        "group_size": _GROUP_SIZE if plan else None,
        "cache_path": str(target) if target else None,
        "cache_hit": hit,
        "prequantized": bundle is not None,
        "weight_bytes": sum(w.nbytes for _, w in weights),
        "vae_q8_layers": {k: sorted(v) for k, v in vae_q8.items()} if vae_q8 else None,
        "quantized_layers": dict(Counter(map(str, plan.values()))),
        "modules": {k: dict(v) for k, v in modules.items()},
    }
