"""Run with tools/ming_reference/.venv/bin/python -m unittest discover -s tools/ming_reference/tests -p test_pacespeech_runtime.py."""

from types import SimpleNamespace
import unittest

import mlx.core as mx
import numpy as np
from mlx_audio.tts.models.bailingmm import Model

from tools.ming_reference.runtime import MingRuntime, prepare_prompt, split_text


class TinyMing:
    """Use the real sampler's prompt builder with character IDs and tiny patches."""

    ming3 = chat_layout = True
    sample_rate = 44100
    llm_args = SimpleNamespace(hidden_size=2)
    _speaker_embeddings = Model._speaker_embeddings
    _prepare_input_embed = Model._prepare_input_embed

    def __init__(self):
        self.model = SimpleNamespace(model=SimpleNamespace(
            word_embeddings=lambda ids: mx.ones((*ids.shape, 2), mx.bfloat16)
        ))
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 0)
        self.audio = SimpleNamespace(decode=self.decode)
        self.calls = []

    def _encode(self, text):
        return [0] if text == "<|vision_start|>" else list(map(ord, text))

    def sample(self, text, flow_steps, **kwargs):
        self.calls.append((text, flow_steps))
        yield mx.random.normal((1, 1, 2)), len(text) <= 3

    def decode(self, latents, **kwargs):
        return latents.reshape(1, -1).astype(mx.bfloat16), None, None


class TestMingRuntime(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_decode_keeps_partial_last_syllable_and_trims_long_silence(self):
        runtime = MingRuntime(TinyMing())
        n = runtime.sample_rate
        wave = mx.ones((1, n + 45, 1))
        self.assertEqual(len(runtime.decode([wave])), n + 45)
        silence = mx.zeros((1, n, 1))
        self.assertEqual(len(runtime.decode([wave, silence])), 14 * n // 10)

    def test_kana_and_hangul_do_not_escape_fragment_budget(self):
        for text in ("こんにちは。" * 20, "안녕하세요." * 20):
            parts = split_text(text)
            self.assertGreater(len(parts), 1)
            self.assertEqual("".join(parts), text)

    def test_dense_prompt_separates_instruction_and_uses_speaker_slot(self):
        model = TinyMing()
        prompt = prepare_prompt(model, None, "Speak softly.", "ja")
        ids, embeds = model._prepare_input_embed(text="こんにちは。", **prompt)
        tokens = "".join(map(chr, ids[0].tolist()))
        self.assertIn("Target language: Japanese.\n", tokens)
        self.assertIn("<|im_start|>user\n", tokens)
        self.assertTrue(tokens.endswith(
            " Text input:\nこんにちは。<|im_end|>\n"
            "<|im_start|>assistant\nSpeak softly.<|im_end|><audio>"
        ))
        self.assertEqual(embeds.dtype, mx.bfloat16)
        self.assertEqual(embeds[0, tokens.index("\0") + 1].tolist(), [0, 0])

    def test_voice_caption_and_freeform_are_mutually_exclusive(self):
        model = TinyMing()
        prompt = prepare_prompt(model, "灵小柔", None, "auto")
        self.assertIn('"IP": "灵小柔"', prompt["instruction"])
        self.assertNotIn("Target language:", prompt["prompt"])
        with self.assertRaises(ValueError):
            prepare_prompt(model, "US_Emma", "Speak softly.", "en")

    def test_voice_ids_and_instructions(self):
        model = TinyMing()
        for voice in ("灵信远_高兴", "UK_Charlotte", "灵楷"):
            prompt = prepare_prompt(model, voice, None, "auto")
            self.assertIn(voice, prompt["instruction"])
        for voice in ("US_Typo", "Speak faster", ""):
            with self.assertRaisesRegex(ValueError, "voice"):
                prepare_prompt(model, voice, None, "en")
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare_prompt(model, None, "   ", "en")

    def test_retry_discards_truncated_audio_and_preserves_seed(self):
        model = TinyMing()
        runtime = MingRuntime(model)
        chunks = runtime.generate("中文测试。", seed=42, steps=5)
        first = next(chunks)
        self.assertEqual(model.calls, [("中文测试。", 5), ("中文", 5)])
        audio = np.concatenate([first, *chunks])
        self.assertEqual(model.calls[-1], ("测试。", 5))
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (4,))
        repeat = np.concatenate(list(runtime.generate("中文测试。", seed=42, steps=5)))
        np.testing.assert_array_equal(audio, repeat)
        with self.assertRaisesRegex(RuntimeError, "stop token"):
            list(runtime.generate("Supercalifragilistic."))

    def test_long_text_keeps_decimals_and_sentence_order(self):
        text = "这里的比值是 3.14。" * 10
        parts = split_text(text)
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(parts), text)
        self.assertEqual(sum(s.count("3.14") for s in parts), 10)
