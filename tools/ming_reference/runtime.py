"""Local Ming-3.0 Dense inference. Consume one request at a time (MLX global RNG)."""

from collections.abc import Iterator
import re

import mlx.core as mx
import numpy as np
from mlx_audio.tts.models.bailingmm.bailingmm import (
    MING3_MAX_FRAGMENT_LENGTH,
    MING3_TARGET_LANGUAGES,
    Model,
    _add_period,
    _split_fragments,
    ming3_instruction,
)

from . import LANGUAGES
from .fast_audio import decode_batch as decode_audio

_CHINESE_VOICE = re.compile(r"[\u4e00-\u9fff]+(?:_[\u4e00-\u9fff]+)*(?: \([\u4e00-\u9fff]+\))?")
_ENGLISH_VOICES = ("US_Emma", "UK_George", "UK_Charlotte")
_TARGETS = {"zh": "Chinese", "en": "English", **MING3_TARGET_LANGUAGES}


def split_text(text: str) -> list[str]:
    if not text.strip():
        raise ValueError("Text must not be empty")
    parts = _split_fragments(_add_period(text), MING3_MAX_FRAGMENT_LENGTH)
    # MLX's Chinese/English counter ignores kana and Hangul entirely.
    pending = parts[::-1]
    out = []
    while pending:
        part = pending.pop()
        if len(re.findall(r"[ぁ-ヿ가-힣]", part)) > MING3_MAX_FRAGMENT_LENGTH:
            left, right = _bisect(part)
            pending.extend((right, left))
        else:
            out.append(part)
    return out


def prepare_prompt(
    model: Model, voice: str | None, instruct: str | None, language: str
) -> dict:
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported Ming language: {language}")
    if voice is not None and instruct is not None:
        raise ValueError("Choose either a built-in voice or a freeform instruction")
    if voice is not None and voice not in _ENGLISH_VOICES and not _CHINESE_VOICE.fullmatch(voice):
        raise ValueError(f"Invalid Ming voice name: {voice}")
    if instruct is not None:
        instruct = instruct.strip()
    if instruct == "":
        raise ValueError("Instruction must not be empty")

    prompt = "Please generate speech based on the following description.\n"
    if language != "auto":
        prompt += f"Target language: {_TARGETS[language]}.\n"
    return dict(
        prompt=prompt,
        instruction=ming3_instruction(ip=voice) if voice else instruct,
        spk_emb=model._speaker_embeddings(None, use_zero_spk_emb=bool(voice or instruct)),
    )


def _bisect(text: str) -> tuple[str, str]:
    # Preserve English words, numbers and inline tags when shortening a fragment.
    units = re.findall(r"\[[^\]]+\]|[a-zA-Z]+|\d+(?:[.,]\d+)*|.", text)
    if len(units) < 2:
        raise RuntimeError("Ming exhausted its context without a stop token")
    mid = len(units) // 2
    return "".join(units[:mid]).strip(), "".join(units[mid:]).strip()


class MingRuntime:
    def __init__(self, model: Model):
        if not model.ming3:
            raise ValueError("Expected a Ming-3.0 Dense model")
        self.model = model
        self.sample_rate = model.sample_rate
        self.checkpoint = None

    def decode(self, latents: list[mx.array]) -> np.ndarray:
        return self.decode_batch([latents])[0]

    def decode_batch(self, rows: list[list[mx.array]]) -> list[np.ndarray]:
        return [self._trim(wave) for wave in decode_audio(self.model, rows)]

    def _trim(self, samples: np.ndarray) -> np.ndarray:
        # Trim on the host after a single transfer. Count the partial final
        # frame as well, so the last syllable survives a non-aligned VAE output.
        frame = self.sample_rate // 10
        starts = np.arange(0, samples.size, frame)
        sums = np.add.reduceat(np.abs(samples), starts)
        loud = np.flatnonzero(sums > 1e-3 * np.minimum(frame, samples.size - starts))
        end = (loud[-1] + 1) * frame if loud.size else 0
        return samples[:end + 3 * frame]

    def generate(
        self,
        text: str,
        *,
        voice: str | None = None,
        instruct: str | None = None,
        seed: int = 0,
        steps: int = 10,
        language: str = "auto",
    ) -> Iterator[np.ndarray]:
        if steps < 1:
            raise ValueError("Diffusion steps must be positive")
        prompt = prepare_prompt(self.model, voice, instruct, language)
        mx.random.seed(seed)
        yield from self._generate(split_text(text), prompt, steps)

    def generate_fragment(
        self, fragment: str, *, prompt: dict, seed: int, steps: int, stream=None
    ) -> np.ndarray:
        """Generate one already segmented fragment, including any retries."""
        mx.random.seed(seed)
        parts = list(self._generate([fragment], prompt, steps, stream))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _generate(self, fragments, prompt, steps, stream=None):
        pending = fragments[::-1]
        while pending:
            fragment = pending.pop()
            latents = []
            # sample() creates fresh per-layer KV caches and enforces the 512
            # position limit. generate() discards the stop flag at that limit.
            for patch, stopped in self.model.sample(
                text=fragment, flow_steps=steps, **prompt
            ):
                latents.append(patch)
                if self.checkpoint:
                    self.checkpoint()
                if stopped:
                    yield self.decode(latents)
                    break
                if stream:
                    stream.progress(len(latents), [latents], [False])
            else:
                if stream and stream.sent:
                    raise RuntimeError("Cannot retry a sentence after streaming its prefix")
                # A split may yield several pieces. Publish their concatenation once.
                stream = None
                left, right = _bisect(fragment)
                pending.extend((right, left))
