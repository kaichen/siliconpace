"""MLX inference optimization for Ming-3.0's fixed-size diffusion patches."""

from functools import lru_cache, partial
import math
from weakref import proxy

import mlx.core as mx
from mlx_audio.tts.models.bailingmm.bailingmm import Aggregator, get_epss_timesteps


_STEPS = 10


def _solver(dit, batch, dtype):
    # Preserve the original projection shapes. MLX chooses different QMM and
    # BF16 reduction paths when pruning the final block down to a single query.
    t = get_epss_timesteps(_STEPS, dtype)
    t = t - (mx.cos(math.pi / 2 * t) - 1 + t)
    times = [dit.t_embedder(mx.full((2 * batch,), t[i], dtype=dtype))[:, None, :]
             for i in range(_STEPS)]
    deltas = [t[i + 1] - t[i] for i in range(_STEPS)]
    mx.eval(times, deltas)

    @mx.compile
    def solve(y, c, history, cfg):
        cond = dit.c_embedder(mx.concatenate([c, mx.zeros_like(c)]))
        past = dit.x_embedder(mx.concatenate([history, history]))
        trajectory = [y]
        for time, dt in zip(times, deltas):
            now = dit.x_embedder(mx.concatenate([y, y]))
            x = mx.concatenate([time + cond, past, now], axis=1)
            for block in dit.blocks:
                x = block(x, None, dit.rotary_embed)
            pred, null = mx.split(dit.final_layer(x)[:, -1:], 2)
            y = y + dt * (pred + (pred - null) * cfg).astype(dtype)
            trajectory.append(y)
        return trajectory

    return solve


class _CompiledAggregator(Aggregator):
    def __call__(self, x, mask=None):
        if mask is not None or x.shape[1] != 1:
            return super().__call__(x, mask)
        return self._project(x)


def install_fast_flow(model) -> bool:
    """Install once after loading, quantizing and freezing the inference weights."""
    if not model.ming3 or model.training:
        return False

    cfm = model.flowloss.cfm
    if not cfm.ming3_sampling or "sample" in vars(cfm):
        return False

    # Keep RNG ownership in FlowLoss.sample and batch._noise. The original
    # solver still handles stochastic sampling and nonstandard schedules.
    dit = cfm.model
    dit.forward_with_cfg = mx.compile(partial(type(dit).forward_with_cfg, proxy(dit)))
    original = partial(type(cfm).sample, proxy(cfm))
    # Cache one default-schedule graph per active batch size (1..4).
    solver = lru_cache(maxsize=4)(partial(_solver, proxy(dit)))

    def sample(noise, c, latent_history, steps=10, cfg_scale=1.0,
               sway_sampling_coef=-1.0, use_epss=True, patch_size=1,
               sigma=0.25, temperature=1.5, sde_noise=None):
        if (temperature != 0 or sde_noise is None or patch_size != 1
                or not use_epss or sway_sampling_coef != -1.0 or steps != _STEPS):
            return original(noise, c, latent_history, steps, cfg_scale,
                            sway_sampling_coef, use_epss, patch_size, sigma,
                            temperature, sde_noise)
        solve = solver(noise.shape[0], noise.dtype)
        trajectory = solve(noise, c, latent_history, cfg_scale)
        return trajectory[-1], trajectory

    cfm.sample = sample
    agg = getattr(model, "linear_proj_audio", None)
    if type(agg) is Aggregator:
        # Python resolves __call__ on the class. Keep this instance's weight tree.
        agg._project = mx.compile(partial(Aggregator.__call__, proxy(agg)))
        agg.__class__ = _CompiledAggregator
    return True
