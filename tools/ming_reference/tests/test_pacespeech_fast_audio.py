"""Exercise the Ming decoder and GPU ISTFT without downloading weights."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx_audio.tts.models.bailingmm.bailingmm import Decoder

from tools.ming_reference.fast_audio import _istft, decode_batch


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
    def test_fp64_overlap_add(self):
        head = self.decoder.head
        n, hop = head.n_fft, head.hop_length
        pad = (n - hop) // 2
        w = np.asarray(head.istft.window.astype(mx.float32)).astype(np.float64)
        rows = [mx.random.normal((t, n + 2)) for t in (1, 3, 69)]
        for wave, pred in zip(_istft(head, rows), rows, strict=True):
            mag, phase = np.split(np.asarray(pred).astype(np.float64), 2, axis=1)
            spectrum = np.minimum(np.exp(mag), 100) * np.exp(1j * phase)
            audio = np.zeros((len(mag) - 1) * hop + n)
            env = np.zeros_like(audio)
            for i, frame in enumerate(np.fft.irfft(spectrum, n=n)):
                start = i * hop
                audio[start:start + n] += frame * w
                env[start:start + n] += w**2
            ref = (audio / np.maximum(env, 1e-11))[pad:-pad]
            self.assert_wave(wave, ref)
            self.assert_wave(wave[-hop:], ref[-hop:])

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_masked_batch_across_sliding_window(self):
        # Isolate mask and interpolation errors from BF16 batch rounding.
        decoder = self.decoder
        decoder.set_dtype(mx.float32)
        model = SimpleNamespace(audio=SimpleNamespace(decoder=decoder))
        rows = [[mx.random.normal((1, n, 64))] for n in (17, 19, 14, 16)]
        layer = decoder.decoder.layers[0]
        with patch.object(type(layer), "__call__", wraps=layer.__call__) as forward:
            waves = decode_batch(model, rows)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(forward.call_args.args[0].shape[:2], (4, 76))
        for wave, row in zip(waves, rows, strict=True):
            ref, _, _ = decoder.low_level_reconstruct(row[0])
            ref = np.asarray(ref[0])
            self.assert_wave(wave, ref)
            self.assert_wave(wave[-882:], ref[-882:])

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_bf16_batch_log_mel(self):
        from transformers.audio_utils import mel_filter_bank

        # Same latents and original lengths. Compare 80 log-Mel bands in
        # float64 on a common 80 dB scale, without aligning or stretching audio.
        bank = mel_filter_bank(1025, 80, 0, 22050, 44100, norm="slaney", mel_scale="slaney")
        window = np.hanning(2049)[:-1]

        def power(wave):
            padded = np.pad(wave.astype(np.float64), 1024)
            frames = np.lib.stride_tricks.sliding_window_view(padded, 2048)[::441]
            return np.abs(np.fft.rfft(frames * window))**2 @ bank

        model = SimpleNamespace(audio=SimpleNamespace(decoder=self.decoder))
        rows = [[mx.random.normal((1, n, 64), dtype=mx.bfloat16)] for n in (17, 19, 14, 16)]
        serial = decode_batch(model, rows, batched=False)
        for ref, wave in zip(serial, decode_batch(model, rows), strict=True):
            self.assertEqual(wave.shape, ref.shape)
            target = power(ref)
            bands = np.stack([target, power(wave)]) / (target.max() * 1e-8)
            a, b = 10 * np.log10(np.maximum(1., bands))
            self.assertLess(np.sum((a - b)**2), 1e-3 * np.sum(a**2))  # SNR > 30 dB

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_uneven_rows_avoid_excess_padding(self):
        decoder = self.decoder
        model = SimpleNamespace(audio=SimpleNamespace(decoder=decoder))
        rows = [
            [mx.random.normal((1, 1, 64), dtype=mx.bfloat16) for _ in range(n)]
            for n in (17, 1, 5)
        ]
        with patch("tools.ming_reference.fast_audio._decode_padded") as padded:
            waves = decode_batch(model, rows)
            padded.assert_not_called()
        self.assertEqual(len(waves), len(rows))
        for wave, row in zip(waves, rows):
            ref, _, _ = decoder.low_level_reconstruct(mx.concatenate(row, axis=1))
            self.assert_wave(wave, np.asarray(ref[0]))
