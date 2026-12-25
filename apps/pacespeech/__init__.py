"""PaceSpeech, local Ming-3.0 Dense synthesis on Apple silicon."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "ming-3.0-tts-0.5b"
DEFAULT_CACHE = Path.home() / ".cache" / "siliconpace" / "pacespeech"
LANGUAGES = ("auto", "zh", "en", "de", "es", "fr", "ko", "ja")
