"""Small deterministic MLX batch tests, no checkpoint needed."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from apps.pacespeech.batch import _noise, generate_batch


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
            decode=lambda parts: np.asarray(mx.concatenate(parts, axis=1)).ravel(),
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

    def test_only_retry_unfinished_row(self):
        with patch("apps.pacespeech.batch.MING3_MAX_CACHE_LEN", 9):
            waves = generate_batch(
                self.runtime, ["abcde", "a"], prompt={}, seeds=[1, 2], steps=5
            )
        self.runtime.generate_fragment.assert_called_once_with(
            "abcde", prompt={}, seed=1, steps=5
        )
        np.testing.assert_array_equal(waves[0], [-1])
        np.testing.assert_array_equal(waves[1], np.arange(1, 9))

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
