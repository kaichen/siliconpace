"""Exercise the Ming decoder and GPU ISTFT without downloading weights."""

from types import SimpleNamespace
import unittest

import mlx.core as mx
import numpy as np
from mlx_audio.tts.models.bailingmm.bailingmm import Decoder

from apps.pacespeech.fast_audio import _istft, decode_batch


class TestFastAudio(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.gpu if mx.metal.is_available() else mx.cpu))
        mx.random.seed(7)
        self.decoder = Decoder(
            dict(model_type="qwen2", hidden_size=64, intermediate_size=128,
                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                 vocab_size=1, rms_norm_eps=1e-6, use_sliding_window=True,
                 sliding_window=64, max_window_layers=0),
            output_dim=882, latent_dim=64, patch_size=4,
        )
        self.decoder.set_dtype(mx.bfloat16)

    def assert_wave(self, wave, expected):
        self.assertEqual(wave.shape, expected.shape)
        self.assertEqual(wave.dtype, np.float32)
        self.assertLess(np.linalg.norm(wave - expected) / np.linalg.norm(expected), 1e-5)

    def test_cpu(self):
        with mx.stream(mx.cpu):
            decoder = self.decoder
            audio = SimpleNamespace(decoder=decoder, decode=decoder.low_level_reconstruct)
            row = mx.ones((1, 2, 64), dtype=mx.bfloat16)
            waves = decode_batch(SimpleNamespace(audio=audio), [[row]])
            ref, _, _ = audio.decode(row)
            np.testing.assert_array_equal(waves[0], np.asarray(ref[0]))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_short_windows_and_packed_boundaries(self):
        head = self.decoder.head
        rows = [mx.random.normal((1, n, 64), dtype=mx.bfloat16) for n in (1, 2, 5)]
        waves = _istft(head, [head.out(x)[0] for x in rows])
        self.assertEqual(len(waves), len(rows))
        for wave, x in zip(waves, rows):
            self.assert_wave(wave, np.asarray(head(x)[0]))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_mixed_lengths_across_sliding_window(self):
        decoder = self.decoder
        model = SimpleNamespace(audio=SimpleNamespace(decoder=decoder))
        rows = [
            [mx.random.normal((1, 1, 64), dtype=mx.bfloat16) for _ in range(n)]
            for n in (17, 1, 5)
        ]
        waves = decode_batch(model, rows)
        self.assertEqual(len(waves), len(rows))
        for wave, row in zip(waves, rows):
            ref, _, _ = decoder.low_level_reconstruct(mx.concatenate(row, axis=1))
            self.assert_wave(wave, np.asarray(ref[0]))
