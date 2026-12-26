"""Exercise scheduling decisions and the public WAV transaction without a checkpoint."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from apps.pacespeech import __main__ as cli
from apps.pacespeech.scheduler import BatchPlanner


Q8 = {"precision": "q8", "weight_bytes": 12000, "quantized_layers": {"8": 12}}


class SchedulingTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.equal = ["小河边。", "吹着风。", "白云过。", "鸟儿飞。"]

    def planner(self, **changes):
        params = dict(device="test", model=Q8, steps=10, compiled=True)
        return BatchPlanner(self.cache, **{**params, **changes})

    def test_learn_from_real_fragments_and_isolate_profiles(self):
        planner = self.planner()
        self.assertEqual(planner.choose(["好。", "差别很大的句子。"]), 1)
        self.assertEqual(planner.choose(self.equal), 2)
        planner.observe(2, 1.0, 3.0, 0.0)
        planner.save()
        self.assertEqual(self.planner().choose(self.equal), 4)
        for changes in [dict(steps=5), dict(compiled=False), dict(device="second"), dict(pace="eco"),
                        dict(model={**Q8, "precision": "q4"})]:
            self.assertEqual(self.planner(**changes).choose(self.equal), 2)
        self.assertEqual(planner.choose(self.equal[:3], "4"), 2)
        self.assertEqual(planner.choose(self.equal, "1"), 1)
        planner.path.write_text("broken")
        self.assertEqual(self.planner().choose(self.equal), 2)

    def test_energy_can_outweigh_speed_and_wider_batches_can_recover(self):
        planner = self.planner()
        planner.observe(1, 1.0, 1.0, 4.0)
        planner.observe(2, 1.5, 1.0, 9.0)
        self.assertEqual(planner.choose(self.equal[:2]), 1)
        planner.observe(4, 2.0, 1.0, 6.0)
        self.assertEqual(planner.choose(self.equal), 4)
        planner.observe(4, 9.0, 1.0, 6.0)
        self.assertEqual(planner.choose(self.equal), 1)


class SpeechCliTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "model.safetensors").touch()
        self.input = self.root / "input file.txt"
        self.input.write_text("第一句。第二句。", encoding="utf-8-sig")
        self.dest = self.root / "new speech"
        self.args = cli.arguments([
            "synthesize", "--model", str(self.root), "--input", str(self.input),
            "--cache-dir", str(self.root), "--output-dir", str(self.dest),
            "--no-fast-flow", "--seed", "4294967295",
        ])
        model = SimpleNamespace(ming3=True, sample_rate=44100, _speaker_embeddings=lambda *a, **kw: [])
        self.load = self.enterContext(patch("apps.pacespeech.quantize.load_ming", return_value=(model, Q8)))
        self.enterContext(patch("apps.pacespeech.runtime.split_text", return_value=["第一句。", "第二句。"]))
        self.batch = self.enterContext(patch("apps.pacespeech.batch.generate_batch"))
        self.enterContext(patch("apps.pacespeech.pace.load_library", return_value=None))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_utf8_stable_seeds_pcm_clipping_metadata_and_no_overwrite(self):
        self.batch.return_value = [np.array([0.2, 1.2]), np.array([-1.1])]
        cli.execute(self.args)
        self.assertEqual(self.batch.call_args.kwargs["seeds"], [2**32 - 1, 0])
        report = json.loads((self.dest / "run.json").read_text())
        self.assertEqual(report["text"], "第一句。第二句。")
        self.assertEqual(report["voice"], "灵小柔")
        self.assertEqual(report["clipped_samples"], 2)
        self.assertEqual(report["batches"][0]["samples"], [2, 1])
        self.assertIsNone(report["gpu_joules_estimate"])
        self.assertEqual(report["pace"]["mode"], "balanced")
        self.assertIsNone(report["pace"]["dcs_gbps"])
        with wave.open(str(self.dest / "speech.wav")) as f:
            self.assertEqual(f.getparams()[:4], (1, 2, 44100, 3))
            self.assertEqual(np.frombuffer(f.readframes(3), "<i2").tolist(), [6553, 32767, -32767])
        with self.assertRaises(FileExistsError):
            cli.execute(self.args)
        self.load.assert_called_once()

    def test_invalid_later_audio_never_publishes_a_partial_result(self):
        for end in [[], [np.zeros(5)], [np.array([np.nan])], [np.array([])]]:
            self.batch.return_value = [np.ones(3), *end]
            with self.assertRaises(RuntimeError):
                cli.execute(self.args)
            self.assertFalse(self.dest.exists())
            self.assertFalse(list(self.root.glob(".pacespeech-*")))

    def test_empty_input_fails_before_loading(self):
        self.input.write_text(" \n")
        with self.assertRaisesRegex(ValueError, "empty"):
            cli.execute(self.args)
        self.load.assert_not_called()
