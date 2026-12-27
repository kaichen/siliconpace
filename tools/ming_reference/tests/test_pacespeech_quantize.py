"""Run the actual Ming loader against a tiny, synthetic dense checkpoint."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

from tools.ming_reference import quantize


class MingQuantization(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.source = self.root / "model.safetensors"
        self.enterContext(patch.object(quantize.Qwen2Tokenizer, "from_pretrained", return_value=None))
        backbone = dict(model_type="qwen2", hidden_size=64, intermediate_size=128,
                        num_hidden_layers=5, num_attention_heads=1, num_key_value_heads=1,
                        rms_norm_eps=1e-6, vocab_size=32)
        block = dict(patch_size=1, depth=1, hidden_size=64, num_heads=1)
        audio = dict(sample_rate=44100, patch_size=4,
                     enc_kwargs=dict(backbone=backbone, latent_dim=16, input_dim=32),
                     dec_kwargs=dict(backbone=backbone, latent_dim=16, output_dim=32))
        config = dict(model_type="dense", llm_config=backbone, audio_tokenizer_config=audio,
                      ditar_config=block, aggregator_config=block)
        (self.root / "config.json").write_text(json.dumps(config))
        model = quantize.Model(config)
        model.set_dtype(mx.bfloat16)
        # The final decoder projection is Q4-exact. Spend its Q8 slot inside.
        proj = model.audio.decoder.decoder.layers[-1].self_attn.q_proj
        proj.weight = mx.zeros_like(proj.weight)
        model.save_weights(str(self.source))

    def load(self, precision):
        return quantize.load_ming(self.root, precision, self.cache)

    def test_native_layers_round_trip(self):
        original, bf16 = self.load("bf16")
        self.assertFalse(self.cache.exists())
        q8, eight = self.load("q8")
        mixed, four = self.load("q4")
        self.assertFalse(hasattr(original.audio, "encoder"))
        self.assertGreater(four["excluded_tensors"]["audio.encoder"], 0)
        self.assertFalse(any(k.startswith("audio.encoder.") for k in mx.load(four["cache_path"])))
        self.assertLess(four["weight_bytes"], eight["weight_bytes"])
        self.assertLess(eight["weight_bytes"], bf16["weight_bytes"])
        self.assertEqual(q8.model.model.layers[2].mlp.up_proj.bits, 8)
        self.assertEqual(mixed.model.model.layers[2].mlp.up_proj.bits, 4)
        self.assertEqual(mixed.audio.decoder.decoder.layers[-1].self_attn.q_proj.bits, 4)
        self.assertEqual(mixed.audio.decoder.decoder.layers[2].self_attn.q_proj.bits, 8)
        self.assertEqual(four["vae_q8_layers"]["self_attn.q_proj"], [0, 1, 2, 3])
        self.assertEqual(four["modules"]["audio.decoder.decoder"], {"4": 7, "8": 28})
        self.assertEqual(mixed.flowloss.cfm.model.blocks[0].attn.to_q.bits, 8)
        self.assertIsInstance(mixed.model.model.embed_tokens, nn.QuantizedEmbedding)
        self.assertTrue(mx.array_equal(original.audio.decoder.head.out.weight,
                                       mixed.audio.decoder.head.out.weight))
        with patch.object(quantize, "_load_original", side_effect=AssertionError), \
             patch.object(mx, "dequantize", side_effect=AssertionError):
            cached, info = self.load("q4")
        self.assertTrue(info["cache_hit"])
        self.assertEqual(info["vae_q8_layers"], four["vae_q8_layers"])
        x = mx.ones((2, 64), dtype=mx.bfloat16)
        self.assertTrue(mx.array_equal(cached.model.model.layers[2].mlp(x),
                                       mixed.model.model.layers[2].mlp(x)))

    def test_portable_bundles_load_without_source_or_local_repacking(self):
        for precision in ("q4", "q8"):
            with self.subTest(precision=precision):
                _, info = self.load(precision)
                folder = self.root / precision
                folder.mkdir()
                config = json.loads((self.root / "config.json").read_text())
                config["siliconpace"] = {"format": "ming-mlx-v1", "precision": precision}
                (folder / "config.json").write_text(json.dumps(config))
                Path(info["cache_path"]).rename(folder / "model.safetensors")
                with patch.object(quantize, "_load_original", side_effect=AssertionError), \
                     patch.object(quantize, "_packed", side_effect=AssertionError):
                    _, ready = quantize.load_ming(folder, precision, self.root / "unused")
                    self.assertTrue(ready["prequantized"])
                    self.assertFalse((self.root / "unused").exists())
                    for field in ("quantized_layers", "weight_bytes", "vae_q8_layers"):
                        self.assertEqual(info[field], ready[field])
                    with self.assertRaisesRegex(ValueError, "Expected a"):
                        quantize.load_ming(folder, "q8" if precision == "q4" else "q4", self.cache)
                    with self.assertRaisesRegex(ValueError, "Expected a"):
                        quantize.load_ming(folder, "bf16", self.cache)

    def test_repair_corrupt_cache_and_invalidate_replaced_source(self):
        _, first = self.load("q8")
        Path(first["cache_path"]).write_bytes(b"truncated")
        _, repaired = self.load("q8")
        self.assertFalse(repaired["cache_hit"])
        self.source.write_bytes(self.source.read_bytes())
        _, changed = self.load("q8")
        self.assertNotEqual(first["cache_path"], changed["cache_path"])

    def test_decoder_weights_are_still_required(self):
        weights = mx.load(str(self.source))
        del weights["audio.decoder.head.out.weight"]
        mx.eval(list(weights.values()))
        mx.save_safetensors(str(self.source), weights)
        with self.assertRaisesRegex(ValueError, "audio.decoder.head.out.weight"):
            self.load("q4")

    def test_interrupted_publication(self):
        with patch.object(nn.Module, "save_weights", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.load("q4")
        self.assertFalse(list(self.cache.rglob("*.safetensors")))
        _, info = self.load("q4")
        self.assertFalse(info["cache_hit"])


if __name__ == "__main__":
    unittest.main()
