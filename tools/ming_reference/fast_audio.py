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


def _decode_padded(decoder, inputs):
    # Interpolate each sequence before padding. Ming clamps the right neighbor
    # to the final frame, so upsampling padded latents would change that frame.
    lengths = [x.shape[1] for x in inputs]
    width = max(lengths)
    x = mx.concatenate([
        mx.pad(row, ((0, 0), (0, width - length), (0, 0)))
        for row, length in zip(inputs, lengths)
    ])
    pos = mx.arange(width)
    query, key = pos[:, None], pos[None, :]
    # Valid queries see only their causal prefix. Padded queries attend to
    # themselves to keep softmax finite. Ming layers apply their sliding window.
    valid = query < mx.array(lengths)[:, None, None, None]
    mask = ((key <= query) & valid) | (key == query)
    for layer in decoder.decoder.layers:
        x = layer(x, mask=mask)
    x = decoder.decoder.norm(x)
    # The last retained samples also overlap future frames. Drop padding
    # before reconstruction so synthetic frames never enter the OLA envelope.
    pred = decoder.head.out(x)
    return [pred[i, :n] for i, n in enumerate(lengths)]


def decode_batch(
    model, latents: list[list[mx.array]], *, batched: bool = True
) -> list[np.ndarray]:
    """Decode before trimming. Set batched=False for the per-row GPU baseline."""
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

    # Cap padding at 25% of the batch. A single long fragment can otherwise
    # multiply the attention and projection work for all shorter fragments.
    lengths = [row.shape[1] for row in rows]
    together = batched and len(rows) > 1 and 3 * len(rows) * max(lengths) <= 4 * sum(lengths)
    inputs = [decoder.fc1(row) for row in rows]
    if decoder.patch_size != -1:
        inputs = [decoder._upsample(x) for x in inputs]
    if together:
        return _istft(decoder.head, _decode_padded(decoder, inputs))

    predictions = []
    for x in inputs:
        dummy = mx.zeros(x.shape[:2], dtype=mx.int32)
        x = decoder.decoder(dummy, input_embeddings=x)
        prediction = decoder.head.out(x)[0]
        if len(rows) > 1:
            mx.async_eval(prediction)
        predictions.append(prediction)
    return _istft(decoder.head, predictions)
