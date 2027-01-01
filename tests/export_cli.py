"""Verify the actual CLI's atomic sidecar path and sample clock."""
import json
import hashlib
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

binary, root = map(Path, sys.argv[1:])
model = root / "models/cohere-transcribe-2-nano-q8_0.gguf"
audio = root / "data/zh_2m.wav"
if not all(path.is_file() for path in (model, audio)):
    sys.exit(77)
with tempfile.TemporaryDirectory(prefix="pacetranscribe-export-") as path:
    dirs = [Path(path) / value for value in ("on", "off")]
    with wave.open(str(audio), "rb") as wav:
        params, data = wav.getparams(), wav.readframes(32000)
    clip = Path(path) / "input.wav"
    with wave.open(str(clip), "wb") as wav:
        wav.setparams(params)
        wav.writeframes(data)
    for dest in dirs:
        args = [str(binary), "transcribe", "--model", str(model), "--input", str(clip),
                "-l", "zh", "--output-dir", str(dest), "--bench"]
        args.append("--segments" if dest.name == "on" else "--no-segments")
        if dest.name == "on":
            args.append("--verify-hash")
        subprocess.run(args, check=True)
        manifest = json.loads((dest / "run.json").read_text())
        assert manifest["engine"] == "PaceTranscribe"
        views = manifest["memory_bytes"]["mapped_weight_views"]
        residency = manifest["counters"]["residency_samples"]
        assert residency[0]["stage"] == "model_open" and residency[-1]["stage"] == "shutdown"
        assert all(0 <= row["resident_weight_bytes"] <= views for row in residency)
        assert residency[-1]["resident_weight_bytes"] > 0
        kernels = manifest["counters"]["kernels"]
        token_bytes = (dest / "token_ids.u32le").read_bytes()
        assert len(token_bytes) == 4 * manifest["emitted_tokens"]
        assert hashlib.sha256(token_bytes).hexdigest() == manifest["token_ids_u32le_sha256"]
        assert "decode_qkv_q8_0" in kernels
        assert all(re.fullmatch(r"[a-z0-9_]+", name) for name in kernels)
        assert manifest["digest_cache_hits"] == dict.fromkeys(("model", "engine"), dest.name == "off")
    # One physical slot, independent of the requested throughput window.
    cache = Path(path) / "shaders"
    for requested in (1, 32):
        dest = Path(path) / f"throughput-{requested}"
        subprocess.run([str(binary), "transcribe", "--model", str(model), "--input", str(clip),
                        "-l", "zh", "--output-dir", str(dest), "--segments", "--profile", "throughput",
                        "--dec-batch", str(requested), "--enc-batch", "16", "--shader-cache", str(cache)], check=True)
        run = json.loads((dest / "run.json").read_text())
        assert run["shader_pipeline_count"] > 0
        assert run["shader_archive_hits"] == (0 if requested == 1 else run["shader_pipeline_count"])
        assert run["requested_dec_batch"] == requested
        assert run["precision"].endswith("cross-f16-self-f16") and run["retry_splits"] == 0
        assert run["effective_dec_batch"] == run["effective_enc_batch"] == run["chunks"] == 1
        assert run["pcm_sha256"] == hashlib.sha256(data).hexdigest() and run["pcm_samples"] == len(data)//2
        assert run["memory_bytes"]["arena_reserved"] == 48_000_000
        assert run["memory_bytes"]["encoder_scratch_reserved"] == 38_000_000
        assert (dest / "segments.jsonl").read_bytes() == (dirs[0] / "segments.jsonl").read_bytes()
    # This real clip loops even with FP32 cross KV. Exercise retries after EOF
    # with only one available decoder slot and verify the original sample clock.
    long_audio = root / "data/zh_75m.wav"
    if long_audio.exists():
        with wave.open(str(long_audio), "rb") as wav:
            wav.setpos(48_755_200)
            source = wav.readframes(505_600)
        looping = Path(path) / "loop.wav"
        with wave.open(str(looping), "wb") as wav:
            wav.setparams(params)
            wav.writeframes(source)
        dest = Path(path) / "recovered"
        subprocess.run([str(binary), "transcribe", "--model", str(model), "--input", str(looping),
                        "-l", "zh", "--output-dir", str(dest), "--profile", "throughput", "--dec-batch", "1"],
                       check=True)
        run = json.loads((dest / "run.json").read_text())
        parts = [json.loads(line) for line in (dest / "segments.jsonl").read_text().splitlines()]
        assert run["pcm_sha256"] == hashlib.sha256(source).hexdigest()
        assert run["retry_decisions"] > 0 and run["retry_splits"] == len(parts) - 1
        assert run["decisions"] - run["emitted_tokens"] == run["chunks"] == len(parts)
        assert parts[0]["start_sample"] == 0 and parts[-1]["end_sample"] == len(source) // 2
        assert all(a["end_sample"] == b["start_sample"] for a, b in zip(parts, parts[1:]))
        assert all(p["text"] and not re.search(r"(.{1,16}?)\1{9,}", p["text"]) for p in parts)
    full = root / "models/cohere-transcribe-2-q8_0.gguf"
    if full.exists():
        dest = Path(path) / "adaptive"
        subprocess.run([str(binary), "transcribe", "--model", str(full), "--input", str(clip),
                        "-l", "zh", "--output-dir", str(dest), "--profile", "throughput", "--ane-adaptive",
                        "--ane-model-dir", str(Path(path) / "absent"), "--bench"], check=True)
        run = json.loads((dest / "run.json").read_text())
        assert run["requested_dec_batch"] == 64 and run["effective_dec_batch"] == 1
        assert run["backend"] == "Metal" and "coreml_encoder" not in run
        assert run["precision"].endswith("cross-f16-self-f16")
        assert run["memory_bytes"]["arena_reserved"] < 64_000_000
        assert "decode_cross_fused_f16" in run["counters"]["kernels"]
    # Force a prefetched prefix followed by streaming reads on compressed input.
    long_flac = Path(path) / "long.flac"
    subprocess.run(["/usr/bin/afconvert", "-f", "flac", "-d", "flac", str(audio), str(long_flac)], check=True)
    with wave.open(str(audio), "rb") as wav:
        original_pcm = wav.readframes(wav.getnframes())
    for requested in (2, 16):
        dest = Path(path) / f"stream-{requested}"
        subprocess.run([str(binary), "transcribe", "--model", str(model), "--input", str(long_flac),
                        "-l", "zh", "--output-dir", str(dest), "--profile", "throughput", "--segments",
                        "--chunker", "s2", "--dec-batch", str(requested), "--max-new-tokens", "4"], check=True)
        run = json.loads((dest / "run.json").read_text())
        assert run["pcm_sha256"] == hashlib.sha256(original_pcm).hexdigest()
        assert run["pcm_samples"] == len(original_pcm)//2
        assert run["retry_splits"] == 0 and run["decisions"] == run["emitted_tokens"]
        assert 2 < run["chunks"] < 16 and run["effective_dec_batch"] == min(run["chunks"], requested)
    assert (dest / "segments.jsonl").read_bytes() == (Path(path) / "stream-2" / "segments.jsonl").read_bytes()
    original_batch = manifest["requested_enc_batch"]
    transcript = (dirs[0] / "transcript.txt").read_bytes()
    assert transcript == (dirs[1] / "transcript.txt").read_bytes()
    assert not (dirs[1] / "segments.jsonl").exists()
    # Exercise the real JSONL boundary with good jobs on both sides of
    # invalid options and an output collision. The process must keep its model.
    first, last = Path(path) / "first", Path(path) / "last"
    request = dict(input=str(clip), language="zh", output_dir=str(first))
    lines = [
        json.dumps(dict(request, id=1, enc_batch=1, dec_batch=2, ane=False)),
        "{", json.dumps(dict(request, id=2, dec_batch=True)),
        json.dumps(dict(request, id=3)),
        json.dumps(dict(request, id="last", output_dir=str(last))),
    ]
    worker = subprocess.run([str(binary), "worker", "--model", str(model), "--bench"],
                            input="\n".join(lines)+"\n", stdout=subprocess.PIPE,
                            text=True, check=True, timeout=90)
    ready, *results = map(json.loads, worker.stdout.splitlines())
    assert ready["status"] == "ready" and ready["load_ms"] > 0 and not ready["ane_loaded"]
    assert [row["id"] for row in results] == [1, None, 2, 3, "last"]
    assert [row["status"] for row in results] == ["complete", "error", "error", "error", "complete"]
    assert "invalid batch" in results[2]["error"]
    for dest in (first, last):
        assert (dest / "transcript.txt").read_bytes() == transcript
        manifest = json.loads((dest / "run.json").read_text())
        assert manifest["resident"] and manifest["timing_ms"]["model_sha256"] == 0
    assert manifest["requested_enc_batch"] == original_batch

    spans = dirs[0] / "segments.jsonl"
    assert "".join(json.loads(line)["text"] for line in spans.read_text().splitlines()).encode()+b"\n" == transcript
    subprocess.run([sys.executable, str(root / "scripts/eval_wer_cer.py"), "--segments",
                    str(spans), "--wav", str(clip)], check=True)
    flac = Path(path) / "input.flac"
    subprocess.run(["/usr/bin/afconvert", "-f", "flac", "-d", "flac", str(clip), str(flac)], check=True)
    denied = subprocess.run([str(binary), "transcribe", "--model", str(model), "--pcm-only",
                             "--input", str(flac), "--output-dir", str(Path(path) / "denied")],
                            text=True, capture_output=True)
    assert denied.returncode != 0 and "PCM16 WAV" in denied.stderr
    converted = Path(path) / "converted"
    subprocess.run([str(binary), "transcribe", "--model", str(model), "--input", str(flac),
                    "-l", "zh", "--output-dir", str(converted)], check=True)
    manifest = json.loads((converted / "run.json").read_text())
    original = json.loads((dirs[0] / "run.json").read_text())
    assert manifest["audio_decoder"] == "AudioToolbox" and not manifest["ffmpeg_used"]
    assert manifest["pcm_sha256"] == original["pcm_sha256"]
    assert (converted / "transcript.txt").read_bytes() == transcript
