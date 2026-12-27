"""Ming DiT and Aggregator projections for frozen inference weights."""

from copy import copy
import math
from weakref import proxy

import mlx.core as mx


def _join(*layers):
    # Q8 packs each output row independently. Keep the original projections
    # as views for the upstream sampler, including masked and non-default calls.
    merged = copy(layers[0])
    for name in merged:
        merged[name] = mx.concatenate([layer[name] for layer in layers])
        for layer, view in zip(layers, mx.split(merged[name], len(layers))):
            layer[name] = view
    return merged


def _rope(x, offset=0):
    # Ming's acoustic stack interleaves even/odd coordinates (unlike Qwen).
    return mx.fast.rope(x, x.shape[-1], traditional=True, base=10000.0,
                        scale=1.0, offset=offset)


def _short_attention():
    # Prepare constants before tracing the solver. One SIMD group computes
    # a whole 64-wide head, including interleaved RoPE and the softmax.
    theta = mx.arange(3)[:, None] * mx.exp(-mx.arange(32) * math.log(10000.) / 32)
    phases = mx.stack([mx.cos(theta), mx.sin(theta)], axis=-1)
    mx.eval(phases)
    kernel = mx.fast.metal_kernel(
        name="ming_short_attention", input_names=["qkv", "phases"], output_names=["out"],
        source="""
            uint lane = thread_position_in_grid.x % 32;
            uint row = thread_position_in_grid.x / 32;
            uint head = row % HEADS;
            uint pos = (row / HEADS) % TOKENS;
            uint batch = row / (TOKENS * HEADS);
            uint start = (batch * TOKENS * 3 * HEADS + head) * 64 + 2 * lane;
            uint qi = start + pos * 3 * HEADS * 64;
            uint f = 2 * (pos * 32 + lane);
            float2 q = float2(qkv[qi], qkv[qi + 1]);
            float2 r = float2(phases[f], phases[f + 1]);
            float2 qr = float2(bfloat2(float2(q.x*r.x - q.y*r.y, q.y*r.x + q.x*r.y)));
            float2 values[TOKENS];
            float scores[TOKENS], peak = -INFINITY;
            #pragma unroll
            for (uint i = 0; i < TOKENS; ++i) {
                uint ki = start + (i * 3 + 1) * HEADS * 64;
                uint vi = ki + HEADS * 64;
                uint j = 2 * (i * 32 + lane);
                float2 k = float2(qkv[ki], qkv[ki + 1]);
                float2 w = float2(phases[j], phases[j + 1]);
                float2 kr = float2(bfloat2(float2(k.x*w.x - k.y*w.y, k.y*w.x + k.x*w.y)));
                values[i] = float2(qkv[vi], qkv[vi + 1]);
                scores[i] = simd_sum(dot(qr, kr)) * 0.125f;
                peak = max(peak, scores[i]);
            }
            float mass = 0;
            float2 result = 0;
            #pragma unroll
            for (uint i = 0; i < TOKENS; ++i) {
                float weight = exp(scores[i] - peak);
                mass += weight;
                result += weight * values[i];
            }
            out[row * 64 + 2 * lane] = bfloat(result.x / mass);
            out[row * 64 + 2 * lane + 1] = bfloat(result.y / mass);
        """,
    )

    def attend(qkv, heads):
        batch, length, _ = qkv.shape
        y, = kernel(
            inputs=[qkv, phases], template=[("TOKENS", length), ("HEADS", heads)],
            grid=(batch * length * heads * 32, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(batch, length, heads * 64)], output_dtypes=[qkv.dtype],
        )
        return y

    return attend


def _attention(attn, x, qkv, index, short=None):
    batch, length, dim = x.shape
    heads, width = attn.heads, attn.dim_head

    def split_heads(y):
        return y.reshape(batch, -1, heads, width).transpose(0, 2, 1, 3)

    if qkv is None:
        # The last query still attends to *all* keys, at its original position.
        q = split_heads(attn.to_q(x[:, index:index + 1]))
        k, v = split_heads(attn.to_k(x)), split_heads(attn.to_v(x))
    else:
        packed = qkv(x)
        if short is not None and width == 64 and length in (2, 3) and packed.dtype == mx.bfloat16:
            return attn.to_out[0](short(packed, heads))
        packed = packed.reshape(batch, length, 3 * heads, width)
        q, k, v = mx.split(packed.transpose(0, 2, 1, 3), 3, axis=1)
    out = mx.fast.scaled_dot_product_attention(
        _rope(q, index), _rope(k), v, scale=width**-0.5
    )
    return attn.to_out[0](out.transpose(0, 2, 1, 3).reshape(batch, -1, dim))


def acoustic_projection(module, *, cls=False):
    """Return the CLS token for aggregation or the current patch for DiT."""
    net = proxy(module)
    packed = [_join(b.attn.to_q, b.attn.to_k, b.attn.to_v) for b in net.blocks[:-1]]
    mx.eval([layer.parameters() for layer in packed])
    short = _short_attention() if mx.default_device() == mx.gpu else None

    def project(x):
        if cls:
            token = net.word_embedder(mx.zeros((x.shape[0], 1), dtype=mx.int32))
            x = mx.concatenate([token, net.x_embedder(x)], axis=1)
        for block, qkv in zip(net.blocks, packed):
            x = x + _attention(block.attn, block.norm1(x), qkv, 0, short)
            x = x + block.mlp(block.norm2(x))

        block = net.blocks[-1]
        index = 0 if cls else x.shape[1] - 1
        attn = _attention(block.attn, block.norm1(x), None, index)
        x = x[:, index:index + 1] + attn
        return net.final_layer(x + block.mlp(block.norm2(x)))

    return project
