"""Offline Ming AudioVAE reconstruction with packed GPU inverse transforms."""

from functools import cache

import mlx.core as mx
import numpy as np


@cache
def _overlap_add():
    # One thread per retained sample. The checkpoint stores a rounded Hann
    # window and boundary samples have fewer overlaps, so normalize locally.
    return mx.fast.metal_kernel(
        name="ming_overlap_add",
        input_names=["frames", "window"],
        output_names=["audio"],
        source="""
            int i = thread_position_in_grid.x;
            int n = i + (NFFT - HOP) / 2;
            int first = max(0, (n + HOP - NFFT) / HOP);
            int last = min(n / HOP, frames_shape[0] - 1);
            float sum = 0, env = 0;
            for (int t = first; t <= last; ++t) {
                int j = n - t * HOP;
                float w = window[j];
                sum += frames[t * NFFT + j] * w;
                env += w * w;
            }
            audio[i] = sum / max(env, 1e-11f);
        """,
    )


def _istft(head, predictions):
    n, hop = head.n_fft, head.hop_length
    mag, phase = mx.split(mx.concatenate(predictions), 2, axis=-1)
    mag = mx.clip(mx.exp(mag), None, 1e2)
    spec = mag * (mx.cos(phase) + 1j * mx.sin(phase))
    frames = mx.fft.irfft(spec, n=n, axis=-1)
    window = head.istft.window.astype(mx.float32)
    waves = []
    start = 0
    for row in predictions:
        length = row.shape[0]
        size = (length - 1) * hop + n - 2 * ((n - hop) // 2)
        (wave,) = _overlap_add()(
            inputs=[frames[start:start + length], window],
            template=[("NFFT", n), ("HOP", hop)],
            grid=(size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(size,)],
            output_dtypes=[mx.float32],
        )
        waves.append(wave)
        start += length
    mx.eval(waves)
    return [np.asarray(wave) for wave in waves]


def decode_batch(model, latents: list[list[mx.array]]) -> list[np.ndarray]:
    """Decode complete fragments in order, before silence trimming."""
    if not latents:
        return []
    rows = [mx.concatenate(parts, axis=1) for parts in latents]
    decoder = getattr(model.audio, "decoder", None)
    if decoder is None or mx.default_device() != mx.gpu:
        waves = []
        for row in rows:
            wave, _, _ = model.audio.decode(row, use_cache=False, last_chunk=True)
            waves.append(np.asarray(wave[0].astype(mx.float32)))
        return waves

    # Keep the original per-row QMM shapes. Even equal-length BF16 rows
    # diverge when MLX picks a different accumulation order at larger M.
    predictions = []
    for row in rows:
        x = decoder.fc1(row)
        if decoder.patch_size != -1:
            x = decoder._upsample(x)
        dummy = mx.zeros(x.shape[:2], dtype=mx.int32)
        x = decoder.decoder(dummy, input_embeddings=x)
        prediction = decoder.head.out(x)[0]
        # Run the current row while Python constructs the next decoder graph.
        if len(rows) > 1:
            mx.async_eval(prediction)
        predictions.append(prediction)
    return _istft(decoder.head, predictions)
