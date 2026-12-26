"""Exercise the mirror download and cache contract without a network connection."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_ming_tts as ming


class FetchMing(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.target = self.directory / "model.safetensors"
        files = patch.object(ming, "SHA256", {self.target.name: hashlib.sha256(b"model").hexdigest()})
        files.start()
        self.addCleanup(files.stop)

    def test_download_then_reuse_offline(self):
        def download(args, check):
            self.assertTrue(check)
            self.assertEqual(args[-1], f"https://hf-mirror.com/{ming.REPO}/resolve/{ming.REVISION}/{self.target.name}")
            Path(args[args.index("--output") + 1]).write_bytes(b"model")
            self.assertFalse(self.target.exists())

        with patch.object(ming.subprocess, "run", side_effect=download) as run:
            ming.fetch(self.directory)
            ming.fetch(self.directory)
            ming.fetch(self.directory, verify_only=True)
            run.assert_called_once()
        self.assertEqual(self.target.read_bytes(), b"model")

    def test_prequantized_fetch_is_separate_and_loadable_offline(self):
        contents = {"config.json": b"mixed", "model.safetensors": b"q4"}
        sums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}

        def download(args, check):
            name = args[-1].split("/")[-1]
            self.assertEqual(args[-1], f"https://hf-mirror.com/{ming.PACKED_REPO}/resolve/"
                                       f"{ming.PACKED_REVISION}/q4/{name}")
            Path(args[args.index("--output") + 1]).write_bytes(contents[name])

        self.target.write_bytes(b"original")
        with patch.dict(ming.PACKED_SHA256, q4=sums), \
             patch.object(ming.subprocess, "run", side_effect=download) as run:
            ming.fetch(self.directory / "q4", packed="q4")
            ming.fetch(self.directory / "q4", verify_only=True, packed="q4")
            self.assertEqual(run.call_count, 2)
        self.assertEqual(self.target.read_bytes(), b"original")
        self.assertEqual((self.directory / "q4/model.safetensors").read_bytes(), b"q4")

    def test_corrupt_download_is_not_published(self):
        with patch.object(ming.subprocess, "run"), self.assertRaisesRegex(ValueError, "SHA-256"):
            ming.fetch(self.directory)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_preserve_existing_files_and_never_fetch_in_verify_mode(self):
        with patch.object(ming.subprocess, "run") as run:
            with self.assertRaises(FileNotFoundError):
                ming.fetch(self.directory, verify_only=True)
            self.target.write_bytes(b"other revision")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ming.fetch(self.directory)
            run.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b"other revision")


if __name__ == "__main__":
    unittest.main()
