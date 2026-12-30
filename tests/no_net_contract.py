"""Role-scoped no-network contract for pacetranscribe and pacespeech."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

SANDBOX = "(version 1)(allow default)(deny network*)"
EXACT_FORBIDDEN = {
    "_socket", "_connect", "_getaddrinfo", "_bind", "_listen", "_accept",
}
SUBSTR_FORBIDDEN = (
    "NSURLSession", "nw_connection", "CFNetwork", "CFStream",
)


def assert_no_network_symbols(binary: Path):
    out = subprocess.run(["/usr/bin/nm", "-u", str(binary)],
                         check=True, text=True, capture_output=True).stdout
    bad = []
    for line in out.splitlines():
        sym = line.strip().split()[-1] if line.strip() else ""
        if sym in EXACT_FORBIDDEN or any(tok in sym for tok in SUBSTR_FORBIDDEN):
            bad.append(sym)
    assert not bad, f"{binary.name} links forbidden network symbols: {bad}"


def assert_sandbox_blocks_loopback():
    probe = (
        "import errno, socket, sys\n"
        "s = socket.socket()\n"
        "try:\n"
        "    s.connect(('127.0.0.1', 9))\n"
        "except OSError as e:\n"
        "    sys.exit(0 if e.errno in (errno.EPERM, errno.EACCES) else 2)\n"
        "finally:\n"
        "    s.close()\n"
        "sys.exit(1)\n"
    )
    subprocess.run(["/usr/bin/sandbox-exec", "-p", SANDBOX, sys.executable, "-c", probe],
                   check=True, timeout=10)


def read_pcm16(wav_path: Path):
    with wave.open(str(wav_path), "rb") as w:
        nf = w.getnframes()
        return struct.unpack(f"<{nf}h", w.readframes(nf))


def check_pacespeech_offline(pacespeech: Path, repo_root: Path, td: Path):
    model_dir = repo_root / "models" / "ming-3.0-tts-0.5b"
    if not ((model_dir / "q8" / "model.safetensors").is_file() or (model_dir / "model.safetensors").is_file()):
        print("no_net_contract: pacespeech checkpoint missing, skipping inference sub-check")
        return
    # Reuse production checkpoint validation (including cache SHA-256 matching) directly.
    chk = subprocess.run(
        ["/usr/bin/sandbox-exec", "-p", SANDBOX, str(pacespeech), "check",
         "--model", str(model_dir), "--precision", "q8"],
        text=True, capture_output=True, timeout=30,
    )
    if chk.returncode != 0:
        if "Ming checkpoint is " in chk.stderr:
            print(f"no_net_contract: pacespeech Q8 unavailable ({chk.stderr.strip()}), skipping inference sub-check")
            return
        raise AssertionError(f"pacespeech check failed ({chk.returncode}): {chk.stderr.strip()}")
    args = [
        str(pacespeech), "synthesize",
        "--model", str(model_dir), "--precision", "q8",
        "--text", "你好。", "-l", "zh", "--voice", "灵小柔",
        "--steps", "5", "--seed", "42",
    ]
    out_plain = td / "tts_plain"
    out_sb = td / "tts_sb"
    subprocess.run([*args, "--output-dir", str(out_plain)], check=True, timeout=60, capture_output=True)
    subprocess.run(["/usr/bin/sandbox-exec", "-p", SANDBOX, *args, "--output-dir", str(out_sb)],
                   check=True, timeout=60, capture_output=True)
    s_plain = read_pcm16(out_plain / "speech.wav")
    s_sb = read_pcm16(out_sb / "speech.wav")
    assert len(s_plain) == len(s_sb) and len(s_plain) > 0, (len(s_plain), len(s_sb))
    max_diff = max(abs(a - b) for a, b in zip(s_plain, s_sb))
    assert max_diff <= 1, f"pacespeech sandbox max_abs_pcm_diff={max_diff}"
    print(f"no_net_contract: pacespeech sandbox OK (samples={len(s_sb)}, max_diff={max_diff})")


def check_pacetranscribe_offline(pacetranscribe: Path, repo_root: Path, td: Path):
    model = None
    for name in ("cohere-transcribe-2-nano-q8_0.gguf", "cohere-transcribe-2-q8_0.gguf"):
        cand = repo_root / "models" / name
        if cand.is_file():
            model = cand
            break
    audio = repo_root / "data" / "zh_2m.wav"
    if not model or not audio.is_file():
        print("no_net_contract: pacetranscribe model/audio missing, skipping inference sub-check")
        return
    clip = td / "clip_2s.wav"
    with wave.open(str(audio), "rb") as src, wave.open(str(clip), "wb") as dst:
        assert src.getnchannels() == 1 and src.getsampwidth() == 2 and src.getframerate() == 16000
        dst.setparams(src.getparams())
        dst.writeframes(src.readframes(32000))
    args = [
        str(pacetranscribe), "transcribe",
        "--model", str(model), "--input", str(clip),
        "-l", "zh", "--no-ane", "--pcm-only",
    ]
    out_plain = td / "asr_plain"
    out_sb = td / "asr_sb"
    subprocess.run([*args, "--output-dir", str(out_plain)], check=True, timeout=60, capture_output=True)
    subprocess.run(["/usr/bin/sandbox-exec", "-p", SANDBOX, *args, "--output-dir", str(out_sb)],
                   check=True, timeout=60, capture_output=True)
    j_plain = json.loads((out_plain / "run.json").read_text())
    j_sb = json.loads((out_sb / "run.json").read_text())
    assert j_sb["emitted_tokens"] > 0, j_sb["emitted_tokens"]
    assert j_plain["token_ids_u32le_sha256"] == j_sb["token_ids_u32le_sha256"], (
        j_plain["token_ids_u32le_sha256"], j_sb["token_ids_u32le_sha256"]
    )
    print(f"no_net_contract: pacetranscribe sandbox OK (tokens={j_sb['emitted_tokens']})")


def main():
    assert len(sys.argv) == 4, f"Usage: {sys.argv[0]} pacetranscribe pacespeech repo_root"
    pacetranscribe = Path(sys.argv[1])
    pacespeech = Path(sys.argv[2])
    repo_root = Path(sys.argv[3])
    assert_no_network_symbols(pacetranscribe)
    assert_no_network_symbols(pacespeech)
    assert_sandbox_blocks_loopback()
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        check_pacetranscribe_offline(pacetranscribe, repo_root, td)
        check_pacespeech_offline(pacespeech, repo_root, td)
    print("no_net_contract: OK")


if __name__ == "__main__":
    main()
