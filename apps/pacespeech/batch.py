"""Batch Ming's autoregressive loop while keeping one noise stream per row."""

import mlx.core as mx
import numpy as np
from mlx_audio.lm.models.cache import BatchKVCache, KVCache
from mlx_audio.tts.models.bailingmm.bailingmm import MING3_MAX_CACHE_LEN

from .runtime import MingRuntime


def _noise(keys, rows, dim, dtype):
    noise = []
    for row in rows:
        key, draw = mx.random.split(keys[row])
        noise.append(mx.random.normal((1, 1, dim), dtype=dtype, key=draw))
        # The single-row sampler draws SDE noise even at temperature zero.
        # Advance past it without allocating the inactive noise trajectory.
        keys[row] = mx.random.split(key)[0]
    return mx.concatenate(noise)


def generate_batch(
    runtime: MingRuntime, fragments: list[str], *, prompt: dict, seeds: list[int], steps: int,
    overlap: bool = False, stream=None,
) -> list[np.ndarray]:
    if len(fragments) != len(seeds) or steps < 1:
        raise ValueError("Expected one seed per fragment and a positive step count")

    def single(i, **options):
        return runtime.generate_fragment(
            fragments[i], prompt=prompt, seed=seeds[i], steps=steps, **options
        )

    if len(fragments) < 2:
        return [single(0, stream=stream)] if fragments else []

    model = runtime.model
    embeds = [model._prepare_input_embed(text=text, **prompt)[1] for text in fragments]
    budgets = [MING3_MAX_CACHE_LEN - x.shape[1] for x in embeds]
    if min(budgets) <= 0:
        raise ValueError("Ming prompt exhausts the 512-position cache")
    # Keep prefill causal and unpadded. Masked left-padding during prefill
    # caused missing words on unequal-length Q8 inputs. Merge only for decode.
    caches = [[KVCache() for _ in range(model.llm_args.num_hidden_layers)] for _ in embeds]
    hidden = mx.concatenate([
        model._forward_llm_hidden(x, c)[:, -1:, :] for x, c in zip(embeds, caches)
    ])
    cache = [BatchKVCache.merge(layer) for layer in zip(*caches)]
    del caches, embeds
    history = mx.zeros((len(fragments), 1, model.latent_dim), dtype=hidden.dtype)
    keys = [mx.random.key(seed) for seed in seeds]
    rows = list(range(len(fragments)))
    latents = [[] for _ in rows]
    complete = [False] * len(rows)

    for step in range(max(budgets)):
        # At max pace the CPU can read the stop decision while diffusion runs.
        # Joint submission used less GPU energy in the four-row benchmark.
        done = None
        if step >= 4:
            done = mx.softmax(model.stop_head(hidden), axis=-1)[:, 0, 1] > 0.5
            if overlap:
                mx.async_eval(done)
        noise = _noise(keys, rows, model.latent_dim, hidden.dtype)
        patch, _ = model.flowloss.cfm.sample(
            noise=noise, c=hidden, latent_history=history, cfg_scale=2.0,
            temperature=0.0, steps=steps, sde_noise=mx.zeros((steps, 1), hidden.dtype),
        )
        if overlap:
            mx.async_eval(patch)
        elif done is None:
            mx.eval(patch)
        else:
            mx.eval(done, patch)
        stops = done.tolist() if done is not None else [False] * len(rows)
        keep = []
        for i, (row, stopped) in enumerate(zip(rows, stops)):
            latents[row].append(patch[i : i + 1])
            complete[row] = stopped
            if not complete[row] and step + 1 < budgets[row]:
                keep.append(i)
        if runtime.checkpoint:
            runtime.checkpoint(patch if overlap else None)
        if not keep:
            break
        if stream:
            stream.progress(step + 1, latents, complete)
        if len(keep) != len(rows):
            rows = [rows[i] for i in keep]
            indices = mx.array(keep)
            for layer in cache:
                layer.filter(indices)
            patch = patch[indices]
        history = patch
        hidden = model._forward_llm_hidden(model.linear_proj_audio(patch), cache)

    # Retry only unfinished rows. Padding the VAE inputs would change the
    # precision of the quantized projections on the original rows.
    if stream and stream.sent and not complete[len(stream.finished)]:
        raise RuntimeError("Cannot retry a sentence after streaming its prefix")
    finished = runtime.decode_batch([parts for parts, ok in zip(latents, complete) if ok])
    waves = iter(finished)
    return [next(waves) if ok else single(i) for i, ok in enumerate(complete)]
