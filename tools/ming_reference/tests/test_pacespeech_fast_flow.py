"""Exercise the installed mlx-audio sampler with small deterministic weights."""

from types import SimpleNamespace
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx_audio.tts.models.bailingmm.bailingmm import Aggregator, FlowLoss

from tools.ming_reference.fast_flow import install_fast_flow


class FastFlowTest(unittest.TestCase):
    def test_repeated_sampling_keeps_inputs_and_rng_live(self):
        mx.random.seed(12)
        flow = FlowLoss(z_channels=8, llm_cond_dim=16, ming3_sampling=True,
                        hidden_size=32, depth=2, num_heads=2)
        flow.eval()
        model = SimpleNamespace(ming3=True, training=False, flowloss=flow)
        z = mx.random.normal((1, 1, 16))
        history = mx.random.normal((1, 1, 8))

        def run():
            mx.random.seed(42)
            first, _ = flow.sample(z, history, steps=5)
            second, _ = flow.sample(-z, -history, steps=5, temperature=0.5)
            return mx.concatenate([first, second]), mx.random.normal((8,))

        expected, rng = run()
        mx.eval(expected, rng)
        self.assertTrue(install_fast_flow(model))
        self.assertFalse(install_fast_flow(model))
        actual, next_rng = run()
        self.assertTrue(mx.allclose(expected, actual, atol=1e-5, rtol=1e-5).item())
        self.assertTrue(mx.array_equal(rng, next_rng).item())

    def test_compiled_trajectory_and_aggregator_match_ming(self):
        for packed in (False, True):
            with self.subTest(fast_projections=packed):
                self._check_trajectory(packed)

    def _check_trajectory(self, packed):
        mx.random.seed(19)
        flow = FlowLoss(z_channels=8, llm_cond_dim=16, ming3_sampling=True,
                        hidden_size=64, depth=2, num_heads=2)
        agg = Aggregator(in_channels=8, llm_input_dim=16, hidden_size=64,
                         depth=2, num_heads=2)
        for component in (flow, agg):
            component.set_dtype(mx.bfloat16)
            component.eval()
            nn.quantize(component, bits=8, class_predicate=lambda name, layer:
                        "blocks." in name and isinstance(layer, nn.Linear))
        model = SimpleNamespace(ming3=True, training=False, flowloss=flow,
                                linear_proj_audio=agg)

        def sample(batch, cfg, steps):
            z = mx.random.normal((batch, 1, 16), dtype=mx.bfloat16)
            history = mx.random.normal((batch, 1, 8), dtype=mx.bfloat16)
            y, trajectory = flow.sample(z, history, cfg=cfg, steps=steps)
            return mx.stack(trajectory), model.linear_proj_audio(y)

        # One long-lived worker may alternate custom and standard schedules.
        cases = ((4, 2., 10), (1, 0., 5), (4, 1., 10))

        def run():
            mx.random.seed(53)
            values = [sample(*params) for params in cases]
            mx.eval(values)
            return values

        expected = run()
        self.assertTrue(install_fast_flow(model, fast_projections=packed))
        for (_, _, steps), ref, actual in zip(cases, expected, run(), strict=True):
            for x, y in zip(ref, actual):
                self.assertEqual(x.dtype, y.dtype)
                self.assertEqual(x.shape, y.shape)
                if packed and steps == 10:
                    target = x.astype(mx.float32).flatten()
                    delta = target - y.astype(mx.float32).flatten()
                    relative = mx.linalg.norm(delta) / mx.linalg.norm(target)
                    self.assertLess(relative.item(), 0.03)
                else:
                    self.assertTrue(mx.array_equal(x, y).item())


if __name__ == "__main__":
    unittest.main()
