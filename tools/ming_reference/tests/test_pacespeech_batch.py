"""Small deterministic MLX batch tests, no checkpoint needed."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from tools.ming_reference.batch import _noise, generate_batch
from tools.ming_reference.pace import Pace


class TinyModel:
    """Count actual non-padding KV positions. End each row at position eight."""

    llm_args = SimpleNamespace(num_hidden_layers=1)
    latent_dim = 1

    def __init__(self):
        self.flowloss = SimpleNamespace(cfm=SimpleNamespace(
            sample=lambda c, **kwargs: (c, None)
        ))
        self.sizes = []

    def _prepare_input_embed(self, text):
        return None, mx.ones((1, len(text), 1))

    def _forward_llm_hidden(self, inputs, cache):
        self.sizes.append(inputs.shape[0])
        x = inputs[:, None, :, :]
        cache[0].update_and_fetch(x, x)
        offset = mx.array(cache[0].offset).astype(mx.float32)
        return offset.reshape(-1, 1, 1)

    def stop_head(self, hidden):
        return mx.concatenate([mx.full(hidden.shape, 7.5), hidden], axis=-1)

    def linear_proj_audio(self, patch):
        return patch


class TestMingBatch(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.runtime = SimpleNamespace(
            checkpoint=Mock(),
            model=TinyModel(), generate_fragment=Mock(return_value=np.array([-1])),
            decode_batch=Mock(side_effect=lambda rows: [
                np.asarray(mx.concatenate(parts, axis=1)).ravel() for parts in rows
            ]),
        )

    def test_merge_stop_and_compress_without_reordering(self):
        waves = generate_batch(
            self.runtime, ["a", "abcd", "ab"], prompt={}, seeds=[1, 2, 3], steps=5
        )
        for wave, start in zip(waves, [1, 4, 2]):
            np.testing.assert_array_equal(wave, np.arange(start, 9))
        self.assertEqual(self.runtime.model.sizes[-3:], [2, 2, 1])
        self.assertEqual(self.runtime.checkpoint.call_count, len(waves[0]))
        self.runtime.generate_fragment.assert_not_called()
        self.runtime.decode_batch.assert_called_once()

    def test_only_retry_unfinished_row(self):
        with patch("tools.ming_reference.batch.MING3_MAX_CACHE_LEN", 9):
            waves = generate_batch(
                self.runtime, ["abcde", "a"], prompt={}, seeds=[1, 2], steps=5
            )
        self.runtime.generate_fragment.assert_called_once_with(
            "abcde", prompt={}, seed=1, steps=5
        )
        self.assertEqual(len(self.runtime.decode_batch.call_args.args[0]), 1)
        np.testing.assert_array_equal(waves[0], [-1])
        np.testing.assert_array_equal(waves[1], np.arange(1, 9))

    def test_early_stop_waits_for_five_patches_in_both_modes(self):
        model = self.runtime.model
        for overlap in (False, True):
            with self.subTest(overlap=overlap), patch.object(model, "stop_head", wraps=model.stop_head) as stop:
                waves = generate_batch(
                    self.runtime, ["abcdefgh", "abcdefghi"], prompt={}, seeds=[1, 2],
                    steps=10, overlap=overlap,
                )
                stop.assert_called_once()
                np.testing.assert_array_equal(waves[0], np.arange(8, 13))
                np.testing.assert_array_equal(waves[1], np.arange(9, 14))

    def test_yield_starts_after_the_pending_patch(self):
        events = []
        now = [0.]

        def finish(pending):
            events.append(pending)
            now[0] += .02

        with (patch("tools.ming_reference.pace.load_library", return_value=None),
              patch("tools.ming_reference.pace.perf_counter", side_effect=lambda: now[0]),
              patch("tools.ming_reference.pace.sleep", side_effect=events.append),
              patch.object(mx, "eval", side_effect=finish), Pace("balanced") as pace):
            now[0] += .05
            pace.checkpoint("free")
            self.assertEqual(events, [])
            pace.budget = .8
            now[0] += .05
            pace.checkpoint("busy")
        self.assertEqual(events[0], "busy")
        self.assertAlmostEqual(events[1], .07 * .25)

    def test_noise_follows_single_sampler_even_after_row_removal(self):
        seeds = [19, 27, 2]
        keys = [mx.random.key(seed) for seed in seeds]
        groups = [[0, 1, 2], [0, 2], [2]]
        actual = [_noise(keys, rows, 64, mx.bfloat16) for rows in groups]
        for row, seed in enumerate(seeds):
            mx.random.seed(seed)
            for rows, batch in zip(groups, actual):
                if row in rows:
                    expected = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                    mx.random.normal((5, 1, 1, 64), dtype=mx.bfloat16)
                    self.assertTrue(mx.array_equal(batch[rows.index(row)], expected[0]).item())
