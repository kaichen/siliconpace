"""Black-box native speech protocol check. Needs only a local packed checkpoint."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


ROOT = Path(__file__).resolve().parents[1]


def check(executable=ROOT / "build/pacespeech", model=ROOT / "models/ming-3.0-tts-0.5b", precision=None):
    model = Path(model)
    if precision is None:
        precision = next((p for p in ("q8", "q4") if (model / p / "model.safetensors").is_file()), None)
        if precision is None and (model / "model.safetensors").is_file():
            quant = json.loads((model / "config.json").read_text()).get("quantization", {})
            bits = quant.get("model.model.layers.2.mlp.down_proj", quant).get("bits")
            precision = {4: "q4", 8: "q8", None: "bf16"}[bits]
    if not precision or not any((p / "model.safetensors").is_file() for p in (model / precision, model)):
        print(f"Skipping native speech check: no local {precision or 'Ming'} checkpoint at {model}")
        return 77
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "语音 output"
        request = dict(text="你好。", output_dir=str(output), id=42, stream=True)
        commands = ["{", json.dumps(dict(request, seed=True)), json.dumps(request),
                    json.dumps(dict(request, id="duplicate")), json.dumps(dict(
                        request, id="second", output_dir=str(root / "second"), stream=False,
                        voice="US_Emma", language="en", text="Good morning."))]
        result = subprocess.run(
            [executable, "worker", "--model", model, "--precision", precision, "--cache-dir", tmp],
            input="\n".join(commands) + "\n", text=True, stdout=subprocess.PIPE, check=True, timeout=180,
        )
        ready, malformed, invalid, *blocks, complete, duplicate, second = map(json.loads, result.stdout.splitlines())
        assert ready["status"] == "ready" and ready["precision"] == precision
        assert malformed["status"] == invalid["status"] == "error" and invalid["id"] == 42
        assert blocks and all(b["status"] == "audio" and b["id"] == 42 and b["sample_rate"] == 44100
                              and len(b["pcm"]) <= 32768 for b in blocks)
        assert complete["status"] == second["status"] == "complete"
        assert complete["id"] == 42 and second["id"] == "second"
        assert duplicate["status"] == "error" and "already exists" in duplicate["error"]
        report = json.loads((output / "run.json").read_text())
        assert report["voice"] == "灵小柔" and report["audio_s"] == complete["audio_s"]
        assert json.loads((root / "second/run.json").read_text())["voice"] == "US_Emma"
        with wave.open(str(output / "speech.wav")) as audio:
            assert audio.getparams()[:4] == (1, 2, 44100, report["samples"])
            pcm = audio.readframes(audio.getnframes())
            assert any(pcm) and pcm == b"".join(base64.b64decode(b["pcm"], validate=True) for b in blocks)
        assert not list(root.glob(".pacespeech-*"))
    return 0


if __name__ == "__main__":
    sys.exit(check(*sys.argv[1:]))
