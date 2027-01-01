"""Exercise the native worker, including gzip and read-only shared mappings."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

tool = sys.argv[1]


def worker(directory, backend, requests):
    data = "".join(json.dumps(dict(id=i, src="en", tgt="zh", **request)) + "\n"
                   for i, request in enumerate(requests))
    proc = subprocess.run([tool, "worker", "--backend", backend, "--models-dir", directory],
                          input=data, text=True, capture_output=True, timeout=90)
    assert proc.returncode == 0, proc.stderr
    ready, *rows = map(json.loads, proc.stdout.splitlines())
    assert ready["status"] == "ready"
    assert [r["id"] for r in rows] == list(range(len(requests)))
    return rows


with tempfile.TemporaryDirectory() as tmp:
    if sys.argv[2] == "missing":
        assert worker(tmp, "cpu", [dict(text="Hello")])[0]["code"] == 503
        Path(tmp, "core.ttpack").write_bytes(b"TTPACK02")
        assert worker(tmp, "cpu", [dict(text="Hello")])[0]["code"] == 503
        sys.exit(0)
    source = Path(os.getenv("TINYTRANSLATE_MODELS_DIR", "models/tinytranslate"))
    for pack in ["core", "en", "en_in", "zh", "zh_out"]:
        raw = source / (pack + ".ttpack")
        if raw.is_file():
            continue
        compressed = raw.with_suffix(".ttpack.gz")
        if not compressed.is_file():
            sys.exit(77)
        with gzip.open(compressed) as f, open(Path(tmp, raw.name), "wb") as dest:
            shutil.copyfileobj(f, dest)
    for raw in source.glob("*.ttpack"):
        if raw.stem in ("core", "en", "en_in", "zh", "zh_out"):
            Path(tmp, raw.name).symlink_to(raw.resolve())
    cases = [dict(text="Hello, world!"), dict(texts=["Cancel", "Save changes", "", "Cancel"]),
             dict(text="<b>Hello</b> <code>user_id</code>", is_html=True, beam=2, ctrl_mask=4, pace="eco"),
             dict(text="The quick brown fox jumps over the lazy dog. " * 15)]
    cpu = worker(source, "cpu", cases)
    gpu = worker(tmp, "metal", cases)
    assert cpu[0]["translation"] == "你好，世界！"
    assert cpu[1]["translations"] == ["取消", "保存更改", "", "取消"]
    assert "<code>user_id</code>" in cpu[2]["translation"]
    assert cpu[3]["pace"] == "balanced" and len(cpu[3]["translation"]) > 100
    for a, b in zip(cpu, gpu):
        assert b["backend"] == "metal" and b["gpu_projections"] > 0
        key = "translations" if "translations" in a else "translation"
        assert a[key] == b[key], (a, b)
