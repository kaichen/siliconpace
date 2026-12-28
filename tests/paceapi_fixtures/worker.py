#!/usr/bin/env python3
"""Speak the real workers' JSONL protocols without loading a model."""

import base64
import json
import os
from pathlib import Path
import struct
import sys
import time
import wave


def emit(status, **fields):
    print(json.dumps(dict(status=status, **fields)), flush=True)


def transcribe(job, out):
    if job["language"] == "xx":
        return emit("error", id=job["id"], error="unsupported language: xx")
    src = Path(job["input"])
    assert src.parent == out.parent and src.name in ("upload", "input.wav")
    with wave.open(str(src)) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
        frames = audio.getnframes()
    segment = dict(index=0, start_sample=0, end_sample=frames, sample_rate_hz=16000, text="早上好。")
    run = dict(timing_ms=dict(startup=10), pace=dict(wait_ms=3), requested_dec_batch=job["dec_batch"])
    if job["ane"]:
        run["coreml_encoder"] = dict(load_ms=5, service_span_ms=20, coreml_jobs=2, reused=True)
    text = "a" * (4 * 1024 * 1024) if Path("large-reply").exists() else segment["text"]
    (out / "transcript.txt").write_text(text + "\n")
    (out / "segments.jsonl").write_text(json.dumps(segment) + "\n")
    (out / "run.json").write_text(json.dumps(run))
    emit("complete", id=job["id"])


def synthesize(job, out):
    text = job["text"]
    if text == "fail":
        return emit("error", id=job["id"], error="private text")
    if job.get("voice") == "unknown":
        return emit("error", id=job["id"], error="Invalid Ming voice name: unknown")
    if text == "timeout":
        time.sleep(15)
    blocks = [struct.pack("<h", sample) * 22050 for sample in (8000, -8000)]
    if text.startswith("frames="):
        frames = int(text.split("=")[1])
        blocks = [struct.pack("<h", 8000) * min(4096, frames - i) for i in range(0, frames, 4096)]
    if job["stream"]:
        for index, block in enumerate(blocks):
            emit("audio", id=job["id"], sample_rate=44100, pcm=base64.b64encode(block).decode())
            if index == 0 and text == "hold":
                while not Path("release").exists():
                    time.sleep(0.01)
    else:
        with wave.open(str(out / "speech.wav"), "wb") as audio:
            audio.setparams((1, 2, 44100, 0, "NONE", ""))
            audio.writeframes(b"".join(blocks))
    emit("complete", id=job["id"], audio_s=sum(map(len, blocks)) / 88200)


# Decode through the very same isolated binary as the installed service.
if sys.argv[1] == "--decode-pcm":
    os.execv(os.environ["PACE_TEST_READER"], ["pacetranscribe", *sys.argv[1:]])
if "--pcm-only" in sys.argv:
    worker = transcribe
else:
    assert Path(sys.argv[0]).name == "pacespeech"
    if sys.argv[1] == "check":
        sys.exit(int((Path.cwd() / "invalid-checkpoint").exists()))
    assert sys.argv[1:3] == ["worker", "--model"]
    assert Path(sys.argv[3]).samefile("models/ming-3.0-tts-0.5b")
    assert sys.argv[4:] == ["--precision", "q8", "--batch-size", "auto", "--pace", "balanced"], sys.argv
    worker = synthesize

emit("ready")
for line in sys.stdin:
    request = json.loads(line)
    with open("jobs.jsonl", "a") as log:
        print(json.dumps(dict(request, pid=os.getpid())), file=log)
    output = Path(request["output_dir"])
    output.mkdir()
    worker(request, output)
