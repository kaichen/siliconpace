"""Serve one offline synthesis request per JSON line, in input order."""

from argparse import Namespace
import base64
import json
from pathlib import Path
import sys

from . import LANGUAGES

_FIELDS = {"text", "output_dir", "language", "voice", "instruct", "seed", "steps", "batch_size", "pace"}


def request(defaults, data):
    unknown = data.keys() - _FIELDS
    if unknown:
        raise ValueError(f"Unknown request fields: {', '.join(sorted(unknown))}")
    args = Namespace(**(vars(defaults) | data))
    for name in ("text", "output_dir"):
        if not isinstance(data.get(name), str) or not data[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    args.output_dir = Path(args.output_dir)
    for value in (args.voice, args.instruct):
        if value is not None and not isinstance(value, str):
            raise ValueError("voice and instruct must be strings")
    if args.voice is not None and args.instruct is not None:
        raise ValueError("Choose either voice or instruct")
    if args.language not in LANGUAGES or args.pace not in ("eco", "balanced", "max"):
        raise ValueError("Invalid language or pace")
    args.batch_size = str(args.batch_size)
    if args.batch_size not in ("auto", "1", "2", "4"):
        raise ValueError("batch_size must be auto, 1, 2 or 4")
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(args.steps) is not int or args.steps < 1:
        raise ValueError("steps must be a positive integer")
    return args


def serve(defaults, ready, synthesize):
    def reply(**fields):
        print(json.dumps(fields, separators=(",", ":")), flush=True)

    reply(status="ready", **ready)
    for line in getattr(sys.stdin, "buffer", sys.stdin):
        identifier = None
        try:
            data = json.loads(line)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            if type(data.get("id")) not in (str, int, type(None)):
                raise ValueError("id must be a string or integer")
            identifier = data.pop("id", None)
            stream = data.pop("stream", False)
            if type(stream) is not bool:
                raise ValueError("stream must be a boolean")
            args = request(defaults, data)
            if stream:
                def emit(pcm, rate):
                    for offset in range(0, len(pcm), 24576):
                        block = base64.b64encode(pcm[offset:offset + 24576]).decode("ascii")
                        reply(status="audio", id=identifier, sample_rate=rate, pcm=block)

                args.emit = emit
            report = synthesize(args)
        except Exception as exc:
            # A bad line or failed synthesis must not discard later requests.
            reply(status="error", id=identifier, error=str(exc))
            continue
        reply(status="complete", id=identifier, output_dir=str(args.output_dir),
              audio_s=report["audio_s"], generation_s=report["generation_s"], total_s=report["total_s"])
