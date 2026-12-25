"""MLX inference optimization for Ming-3.0's fixed-size diffusion patches."""

from functools import partial
from weakref import proxy


def install_fast_flow(model) -> bool:
    """Install once after loading, quantizing and freezing the inference weights."""
    if not model.ming3 or model.training:
        return False

    import mlx.core as mx

    dit = model.flowloss.cfm.model
    if "forward_with_cfg" in vars(dit):
        return False

    # Compile only the stateless, repeated DiT prediction. The original solver
    # keeps its RNG draws, Euler updates and CFG arithmetic outside the graph.
    # A bound method here would retain the model via the compiled callable.
    predict = partial(type(dit).forward_with_cfg, proxy(dit))
    dit.forward_with_cfg = mx.compile(predict)
    return True
