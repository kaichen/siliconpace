"""Exercise publication and rollback without a large model or Core ML."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/coreml"))
import cache_encoder


class CachePublish(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "source.gguf"
        self.model.write_bytes(b"model")
        self.target = self.root / ("a" * 64)
        self.manifest = self.target / "encoder-m3500.json"
        self.compiled = self.target / "encoder-m3500.mlmodelc"

    def export(self, args, **kwargs):
        output = Path(args[args.index("--output") + 1])
        output.mkdir()
        (output / self.compiled.name).mkdir()
        (output / self.manifest.name).write_text(json.dumps({"source_gguf_sha256": self.target.name}))

    def test_publish_after_native_load(self):
        def run(args, **kwargs):
            if "--output" in args:
                return self.export(args)
            self.assertEqual(args, ["pacetranscribe", "--preload-ane", str(self.target)])
            self.assertTrue(self.compiled.is_dir())
            self.assertFalse(self.manifest.exists())

        with patch.object(subprocess, "run", side_effect=run) as process:
            cache_encoder.prepare(self.model, self.target, "pacetranscribe")
        self.assertEqual(process.call_count, 2)
        self.assertTrue(self.manifest.is_file())
        self.assertEqual(set(self.root.iterdir()), {self.model, self.target})

    def test_load_failure_preserves_previous_entry(self):
        self.target.mkdir()
        self.manifest.write_text("previous")

        def run(args, **kwargs):
            if "--output" in args:
                return self.export(args)
            raise subprocess.CalledProcessError(1, args)

        with patch.object(subprocess, "run", side_effect=run), self.assertRaises(subprocess.CalledProcessError):
            cache_encoder.prepare(self.model, self.target, "pacetranscribe")
        self.assertEqual(self.manifest.read_text(), "previous")
        self.assertFalse(self.compiled.exists())

    def test_replaced_source_never_published(self):
        def run(args, **kwargs):
            self.export(args)
            self.model.write_bytes(b"replacement")

        with patch.object(subprocess, "run", side_effect=run), self.assertRaises(ValueError):
            cache_encoder.prepare(self.model, self.target, "pacetranscribe")
        self.assertEqual(list(self.root.iterdir()), [self.model])


if __name__ == "__main__":
    unittest.main()
