"""Check the optimized Ming attention against an independent FP64 calculation."""

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.tts.models.bailingmm.bailingmm import Attention

from tools.ming_reference.fast_projection import _attention, _join, _short_attention


def fp64(a):
    return np.asarray(a.astype(mx.float32), dtype=np.float64)


def linear(layer, x):
    if isinstance(layer, nn.QuantizedLinear):
        # Affine Q8, group size 64. Read the checkpoint bits directly.
        w = np.asarray(layer.weight).view(np.uint8).reshape(-1, layer.scales.shape[1], 64)
        w = w * fp64(layer.scales)[..., None] + fp64(layer.biases)[..., None]
        w = w.reshape(len(w), -1)
    else:
        w = fp64(layer.weight)
    return x @ w.T + (fp64(layer.bias) if 'bias' in layer else 0.0)


def reference_attention(attn, x):
    def heads(layer):
        z = linear(layer, x)
        return z.reshape(*z.shape[:2], attn.heads, attn.dim_head).transpose(0, 2, 1, 3)

    def rotate(y):
        phase = np.outer(np.arange(y.shape[2]), 10000.0 ** (-np.arange(0, y.shape[-1], 2) / y.shape[-1]))
        pairs = y[..., ::2] + 1j * y[..., 1::2]
        rotated = pairs * np.exp(1j * phase)
        return np.stack([rotated.real, rotated.imag], axis=-1).reshape(y.shape)

    q, k = rotate(heads(attn.to_q)), rotate(heads(attn.to_k))
    score = q @ k.swapaxes(-1, -2) / np.sqrt(attn.dim_head)
    weight = np.exp(score - score.max(axis=-1, keepdims=True))
    w = weight / weight.sum(axis=-1, keepdims=True)
    out = (w @ heads(attn.to_v)).transpose(0, 2, 1, 3).reshape(x.shape)
    return linear(attn.to_out[0], out)


class ProjectionTest(unittest.TestCase):
    def test_packed_and_cropped_queries(self):
        mx.random.seed(123)
        attn = Attention(dim=128, heads=2, dim_head=64)
        attn.set_dtype(mx.bfloat16)
        nn.quantize(attn, bits=8, group_size=64)
        short = _short_attention() if mx.metal.is_available() else None
        for length, index in [(2, 0), (3, 2)]:
            x = mx.random.normal((4, length, 128), dtype=mx.bfloat16)
            ref = reference_attention(attn, fp64(x))
            packed = _join(attn.to_q, attn.to_k, attn.to_v)
            cases = [(packed, 0, None), (None, index, None)]
            if short is not None:
                cases.append((packed, 0, short))
            for qkv, pos, kernel in cases:
                actual = mx.compile(lambda z: _attention(attn, z, qkv, pos, kernel))(x)
                expected = ref if qkv is not None else ref[:, pos:pos + 1]
                self.assertEqual(actual.shape, expected.shape)
                error = np.linalg.norm(fp64(actual) - expected) / np.linalg.norm(expected)
                self.assertLess(error, 0.02)
