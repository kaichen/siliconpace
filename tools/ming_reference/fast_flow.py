"""MLX inference optimization for Ming-3.0's fixed-size diffusion patches."""

from functools import lru_cache, partial
import math
from weakref import proxy

import mlx.core as mx
from mlx_audio.tts.models.bailingmm.bailingmm import Aggregator, get_epss_timesteps

from .fast_projection import acoustic_projection

_STEPS = 10


def _solver(dit, batch, dtype, *, project=None):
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
            if project is None:
                for block in dit.blocks:
                    x = block(x, None, dit.rotary_embed)
                prediction = dit.final_layer(x)[:, -1:]
            else:
                prediction = project(x)
            pred, null = mx.split(prediction, 2)
            y = y + dt * (pred + (pred - null) * cfg).astype(dtype)
            trajectory.append(y)
        return trajectory

    return solve


class _CompiledAggregator(Aggregator):
    def __call__(self, x, mask=None):
        if mask is not None or x.shape[1] != 1:
            return super().__call__(x, mask)
        return self._project(x) if self._default_schedule else self._reference(x)


def install_fast_flow(model, *, fast_projections=True) -> bool:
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
    project = acoustic_projection(dit) if fast_projections else None
    solver = lru_cache(maxsize=4)(partial(_solver, proxy(dit), project=project))

    agg = getattr(model, "linear_proj_audio", None)
    if type(agg) is Aggregator:
        # The next patch consumes this projection. Keep the original compiled
        # graph for custom schedules, including across requests in one worker.
        agg._reference = mx.compile(partial(Aggregator.__call__, proxy(agg)))
        agg._project = (mx.compile(acoustic_projection(agg, cls=True))
                        if fast_projections else agg._reference)
        agg._default_schedule = True
        agg.__class__ = _CompiledAggregator
    else:
        agg = None

    def sample(noise, c, latent_history, steps=10, cfg_scale=1.0,
               sway_sampling_coef=-1.0, use_epss=True, patch_size=1,
               sigma=0.25, temperature=1.5, sde_noise=None):
        standard = (temperature == 0 and sde_noise is not None and patch_size == 1
                    and use_epss and sway_sampling_coef == -1.0 and steps == _STEPS)
        if agg is not None:
            agg._default_schedule = standard
        if not standard:
            return original(noise, c, latent_history, steps, cfg_scale,
                            sway_sampling_coef, use_epss, patch_size, sigma,
                            temperature, sde_noise)
        solve = solver(noise.shape[0], noise.dtype)
        trajectory = solve(noise, c, latent_history, cfg_scale)
        return trajectory[-1], trajectory

    cfm.sample = sample
    return True


def prime_fast_flow(model, width):
    """Compile the fixed-width worker graph without using the request RNG."""
    dtype = model.stop_head.bias.dtype
    latent = mx.zeros((width, 1, model.latent_dim), dtype)
    hidden = mx.zeros((width, 1, model.llm_args.hidden_size), dtype)
    patch, _ = model.flowloss.cfm.sample(
        latent, hidden, latent, temperature=0.0, cfg_scale=2.0, sde_noise=mx.zeros((_STEPS, 1), dtype)
    )
    mx.eval(model.linear_proj_audio(patch))
