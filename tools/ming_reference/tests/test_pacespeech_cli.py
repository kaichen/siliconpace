"""Exercise scheduling decisions and the public WAV transaction without a checkpoint."""

from contextlib import redirect_stdout
import base64
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from tools.ming_reference import __main__ as cli
from tools.ming_reference.scheduler import BatchPlanner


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
        self.load = self.enterContext(patch("tools.ming_reference.quantize.load_ming", return_value=(model, Q8)))
        self.enterContext(patch("tools.ming_reference.runtime.split_text", return_value=["第一句。", "第二句。"]))
        self.batch = self.enterContext(patch("tools.ming_reference.batch.generate_batch"))
        self.enterContext(patch("tools.ming_reference.pace.load_library", return_value=None))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_prepare_and_synthesis_select_the_same_prequantized_folder(self):
        variant = self.root / "q8"
        args = cli.arguments(["prepare", "--model", str(self.root), "--prequantized"])
        with patch("scripts.fetch_ming_tts.fetch") as fetch:
            cli.execute(args)
        fetch.assert_called_once_with(variant, False, packed="q8")
        self.assertEqual(self.load.call_args.args[0], variant)
        variant.mkdir()
        (variant / "model.safetensors").touch()
        self.batch.return_value = [np.array([0.2]), np.array([0.3])]
        cli.execute(self.args)
        self.assertEqual(self.load.call_args.args[0], variant)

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

    def worker(self, requests, *flags):
        args = cli.arguments([
            "worker", "--model", str(self.root), "--cache-dir", str(self.root), *flags,
        ])
        source = io.StringIO("".join(
            (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in requests
        ))
        output = io.StringIO()
        with patch("sys.stdin", source), redirect_stdout(output):
            cli.execute(args)
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_worker_reuses_compiled_model_and_resets_request_options(self):
        second = self.root / "second"
        self.batch.return_value = [np.array([0.2]), np.array([0.3])]
        with (patch("tools.ming_reference.fast_flow.install_fast_flow", return_value=True) as install,
              patch("tools.ming_reference.pace.load_library") as load_meter):
            lib = load_meter.return_value
            lib.sp_pace_read.return_value = 0
            lib.sp_pace_budget.return_value = 1.0
            ready, a, b = self.worker([
                dict(id=9, text="Hello!", output_dir=str(self.dest), language="en",
                     instruct="Read slowly", seed=2**32 - 1, steps=5, batch_size=2, pace="max"),
                dict(id="二", text="你好！", output_dir=str(second)),
            ], "--pace", "eco", "--seed", "7")
        self.load.assert_called_once()
        install.assert_called_once_with(self.load.return_value[0])
        lib.sp_pace_create.assert_called_once()
        self.assertEqual(lib.sp_pace_reset.call_count, 2)
        lib.sp_pace_destroy.assert_called_once_with(lib.sp_pace_create.return_value)
        self.assertEqual((ready["status"], ready["compiled_flow"]), ("ready", True))
        self.assertEqual([a["id"], b["id"]], [9, "二"])
        self.assertEqual([call.kwargs["seeds"] for call in self.batch.call_args_list],
                         [[2**32 - 1, 0], [7, 8]])
        for reply in (a, b):
            self.assertEqual(reply["status"], "complete")
            path = Path(reply["output_dir"])
            self.assertTrue((path / "speech.wav").is_file())
            report = json.loads((path / "run.json").read_text())
            self.assertEqual(report["load_s"], 0)
            self.assertTrue(report["compiled_flow"])
            self.assertEqual(report["generation_s"], reply["generation_s"])
            if reply is a:
                self.assertIsNone(report["voice"])
                self.assertEqual(report["instruct"], "Read slowly")
                self.assertEqual((report["steps"], report["pace"]["mode"]), (5, "max"))
            else:
                self.assertIsNone(report["instruct"])
                self.assertEqual(report["voice"], "灵小柔")
                self.assertEqual((report["steps"], report["pace"]["mode"]), (10, "eco"))

    def test_stream_preserves_sentence_order_and_publishes_the_same_pcm_in_wav(self):
        first = np.full(44100, .25, dtype=np.float32)
        second = np.full(22050, -.5, dtype=np.float32)

        def generate(runtime, fragments, *, stream, **options):
            if stream:
                # The right edge can change until the next latent arrives.
                prefix = first[:14112].copy()
                prefix[-3087:] = 1
                runtime.decode = lambda _: prefix
                stream.progress(4, [[1] * 4, [1] * 4], [False, False])
                self.assertEqual(stream.sent, 10584)
            return [first, second]

        self.batch.side_effect = generate
        request = dict(text="第一句。第二句。", output_dir=str(self.dest))
        ready, invalid, *events = self.worker([
            dict(request, stream="true"), dict(request, id=7, stream=True),
            dict(request, id=8, output_dir=str(self.root / "next")),
        ], "--no-fast-flow")
        self.assertEqual((ready["status"], invalid["status"]), ("ready", "error"))
        self.assertEqual([(r["id"], r["status"]) for r in events[-2:]],
                         [(7, "complete"), (8, "complete")])
        blocks = events[:-2]
        self.assertTrue(all((r["id"], r["sample_rate"], r["status"]) == (7, 44100, "audio")
                            for r in blocks))
        raw = b"".join(base64.b64decode(r["pcm"], validate=True) for r in blocks)
        with wave.open(str(self.dest / "speech.wav")) as f:
            self.assertEqual(raw, f.readframes(f.getnframes()))
        np.testing.assert_array_equal(np.frombuffer(raw, "<i2"),
                                      np.rint(np.concatenate([first, second]) * 32767))

    def test_worker_recovers_from_bad_requests_and_failed_render(self):
        req = dict(text="hello", output_dir=str(self.dest), voice="US_Emma")
        self.batch.side_effect = [RuntimeError("failed render"), [np.ones(2), np.ones(2)]]
        ready, *responses = self.worker([
            "{", [], {**req, "id": "invalid", "seed": True}, {**req, "steps": 0},
            {**req, "instruct": "slow"}, {**req, "precision": "q4"}, {**req, "text": " "},
            {**req, "id": "failed"}, req, {**req, "id": "duplicate"},
        ], "--no-fast-flow")
        self.assertFalse(ready["compiled_flow"])
        self.assertEqual([r["status"] for r in responses], ["error"] * 8 + ["complete", "error"])
        self.assertEqual(responses[2]["id"], "invalid")
        self.assertEqual(responses[-3]["error"], "failed render")
        self.assertIsNone(responses[-2]["id"])
        self.assertIn("already exists", responses[-1]["error"])
        self.assertFalse(json.loads((self.dest / "run.json").read_text())["compiled_flow"])
        self.assertEqual(self.batch.call_count, 2)
        self.load.assert_called_once()
        self.assertFalse(list(self.root.glob(".pacespeech-*")))

    def test_publish_preserves_directory_created_during_render(self):
        def concurrent_writer(*args, **kwargs):
            self.dest.mkdir()
            return [np.ones(2), np.ones(2)]

        self.batch.side_effect = concurrent_writer
        with self.assertRaises(FileExistsError):
            cli.execute(self.args)
        self.assertEqual(list(self.dest.iterdir()), [])
        self.assertFalse(list(self.root.glob(".pacespeech-*")))
