"""Command line for off-line synthesis with the dense Ming-3.0 checkpoint."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter
import wave

from . import DEFAULT_CACHE, DEFAULT_MODEL, LANGUAGES


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="pacespeech", description="PaceSpeech • local Ming-3.0-tts-0.5B Dense speech synthesis"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="fetch or verify the pinned checkpoint via hf-mirror")
    generate = commands.add_parser("synthesize", help="write speech.wav and run.json offline")
    worker = commands.add_parser("worker", help="load once and synthesize JSONL requests from stdin")
    worker.set_defaults(language="auto", voice=None, instruct=None)
    for p in (prepare, generate, worker):
        p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="local Ming checkpoint directory")
        p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="local MLX cache")
        p.add_argument("--precision", choices=("bf16", "q8", "q4"), default="q8",
                       help="original, 8-bit affine (default), or mixed 4/8-bit")
    prepare.add_argument("--prequantized", action="store_true",
                         help="download a portable MLX q8 or mixed q4 bundle instead of BF16")
    prepare.add_argument("--verify-only", action="store_true",
                         help="verify checkpoint SHA-256 hashes without downloading or quantizing")
    text = generate.add_mutually_exclusive_group(required=True)
    text.add_argument("--text", help="text to speak")
    text.add_argument("--input", type=Path, help="UTF-8 text file, or - for stdin")
    delivery = generate.add_mutually_exclusive_group()
    delivery.add_argument("--voice", help="built-in Ming voice, e.g. 灵小柔, 灵楷, US_Emma or UK_George")
    delivery.add_argument("--instruct", help="free-form delivery instruction")
    generate.add_argument("-l", "--language", choices=LANGUAGES, default="auto")
    for p in (generate, worker):
        p.add_argument("--steps", type=int, default=10, help="diffusion steps per patch (default 10)")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--pace", choices=("eco", "balanced", "max"), default="balanced",
                       help="GPU/CPU budget (default balanced, always honors thermal pressure)")
        p.add_argument("--batch-size", choices=("auto", "1", "2", "4"), default="auto",
                       help="adaptive fragment scheduling (default) or fixed concurrency")
        p.add_argument("--no-fast-flow", action="store_true", help="use uncompiled MLX denoising")
    generate.add_argument("--output-dir", type=Path, required=True, help="new directory for this synthesis")
    args = parser.parse_args(argv)
    if args.command == "prepare" and args.prequantized and args.precision == "bf16":
        parser.error("--prequantized requires --precision q8 or q4")
    if args.command != "prepare":
        if args.steps < 1:
            parser.error("--steps must be positive")
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be an unsigned 32-bit integer")
    return args


def read_text(args):
    text = args.text
    if text is None:
        text = sys.stdin.read() if args.input == Path("-") else args.input.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError("Text must not be empty")
    return text.strip()


def choose_voice(text, language):
    if language == "zh" or (language == "auto" and re.search(r"[\u3400-\u9fff]", text)):
        return "灵小柔"
    return "US_Emma"


def render(args, text, model, info, directory, compiled, pace):
    import mlx.core as mx
    import numpy as np
    from .batch import generate_batch
    from .runtime import MingRuntime, prepare_prompt, split_text
    from .scheduler import BatchPlanner
    from .stream import AudioStream, pcm16

    runtime = MingRuntime(model)
    voice = args.voice if args.instruct is not None or args.voice is not None else choose_voice(text, args.language)
    prompt = prepare_prompt(model, voice, args.instruct, args.language)
    fragments = split_text(text)
    device = mx.device_info()["device_name"]
    adaptive = args.batch_size == "auto"
    planner = BatchPlanner(args.cache_dir, device=device, model=info, steps=args.steps,
                           compiled=compiled, pace=args.pace)
    emit = getattr(args, "emit", None)
    timings = []
    clipped = samples = cursor = 0
    peak = 0.0
    with wave.open(str(directory / "speech.wav"), "wb") as out:
        start = perf_counter()
        runtime.checkpoint = pace.checkpoint
        out.setparams((1, 2, runtime.sample_rate, 0, "NONE", "not compressed"))
        while cursor < len(fragments):
            limit = pace.limit() if adaptive else BatchPlanner.WIDTHS[-1]
            pending = fragments[cursor:cursor + limit]
            width = planner.choose(pending, args.batch_size)
            seeds = [(args.seed + i) % 2**32 for i in range(cursor, cursor + width)]
            energy, measured = pace.power()
            learn = adaptive and not emit and not pace.pressure
            pressured = pace.pressured
            tick = perf_counter()
            stream = AudioStream(runtime, emit) if emit else None
            parts = generate_batch(
                runtime, pending[:width], prompt=prompt, seeds=seeds, steps=args.steps,
                overlap=args.pace == "max" and pace.budget == 1, stream=stream,
            )
            if stream:
                parts = stream.finish(parts)
            elapsed = perf_counter() - tick
            pace.poll()
            joules, seconds = pace.power()
            watts = (joules - energy) / (seconds - measured) if seconds > measured else None
            if len(parts) != width:
                raise RuntimeError("Ming returned an incomplete batch")
            lengths = []
            for index, part in enumerate(parts, cursor):
                if part.ndim != 1 or not part.size or not np.isfinite(part).all():
                    raise RuntimeError("Ming returned invalid audio")
                magnitude = np.abs(part)
                peak = max(peak, float(magnitude.max()))
                clipped += int((magnitude > 1).sum())
                samples += part.size
                lengths.append(part.size)
                pcm = pcm16(part)
                if not pcm.any():
                    raise RuntimeError(f"Silent audio at fragment {index + 1}")
                out.writeframesraw(pcm.tobytes())
            if learn and pace.pressured == pressured:
                planner.observe(width, elapsed, max(lengths) / runtime.sample_rate, watts or 0.)
            timings.append(dict(first_fragment=cursor, width=width, seconds=elapsed,
                                gpu_watts=watts, samples=lengths))
            cursor += width

        generation = perf_counter() - start
    joules, seconds = pace.power()
    duration = samples / runtime.sample_rate
    if adaptive and not emit:
        planner.save()
    return {
        "engine": "PaceSpeech", "backend": "MLX Metal", "device": device,
        "model": str(args.model.resolve()), "precision": args.precision, "weights": info,
        "text": text, "language": args.language, "voice": voice, "instruct": args.instruct,
        "seed": args.seed, "steps": args.steps, "compiled_flow": compiled,
        "batch_size": args.batch_size, "batches": timings, "fragments": len(fragments),
        "sample_rate": runtime.sample_rate, "samples": samples, "audio_s": duration,
        "peak": peak, "clipped_samples": clipped, "peak_mlx_bytes": mx.get_peak_memory(),
        "generation_s": generation, "rtf": generation / duration,
        "pace": pace.report(),
        "gpu_joules_estimate": joules / seconds * generation if seconds else None,
    }


def check_destination(dest):
    if "\0" in str(dest):
        raise ValueError("Invalid output directory")
    if os.path.lexists(dest):
        raise FileExistsError(f"Output directory already exists: {dest}")


def publish(work, dest):
    # Darwin rename can replace an empty directory created during rendering.
    # Use the same atomic exclusive rename as PaceTranscribe.
    import ctypes
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    if rename(os.fsencode(work), os.fsencode(dest), 0x00000004):  # RENAME_EXCL
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), dest)


def synthesize(args, text, model, info, compiled, pace, start, load_time):
    dest = args.output_dir
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pacespeech-", dir=dest.parent) as tmp:
        work = Path(tmp)
        report = render(args, text, model, info, work, compiled, pace)
        report.update(load_s=load_time, total_s=perf_counter() - start, status="complete")
        (work / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(work, dest)
    return report


def execute(args):
    start = perf_counter()
    # No network access from tokenizers or inference. Only prepare invokes curl.
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.command == "prepare":
        from scripts.fetch_ming_tts import fetch
        if args.prequantized:
            args.model = args.model / args.precision
        fetch(args.model, args.verify_only, packed=args.precision if args.prequantized else None)
        if args.verify_only:
            return
    else:
        if args.command == "synthesize":
            check_destination(args.output_dir)
            text = read_text(args)
        # A downloaded folder can live alongside the original BF16 source.
        variant = args.model / args.precision
        if args.precision != "bf16" and (variant / "model.safetensors").is_file():
            args.model = variant
        if not (args.model / "model.safetensors").is_file():
            raise FileNotFoundError(f"No checkpoint at {args.model}. Run 'pacespeech prepare' first.")

    from .quantize import load_ming
    tick = perf_counter()
    model, info = load_ming(args.model, args.precision, args.cache_dir)
    load_time = perf_counter() - tick
    if args.command == "prepare":
        print(json.dumps(info, indent=2))
        return

    from .fast_flow import install_fast_flow
    from .pace import Pace
    compiled = not args.no_fast_flow and install_fast_flow(model)
    with Pace(args.pace) as pace:
        if args.command == "worker":
            import mlx.core as mx
            from .worker import serve

            if compiled and args.steps == 10 and args.pace == "max" and args.batch_size != "auto":
                from .fast_flow import prime_fast_flow
                prime_fast_flow(model, int(args.batch_size))

            def process(request):
                started = perf_counter()
                check_destination(request.output_dir)
                mx.reset_peak_memory()
                pace.reset(request.pace)
                return synthesize(request, read_text(request), model, info, compiled, pace, started, 0.0)

            ready = dict(load_s=load_time, compiled_flow=compiled, precision=args.precision)
            return serve(args, ready, process)

        report = synthesize(args, text, model, info, compiled, pace, start, load_time)
    print(f"{args.output_dir / 'speech.wav'} · {report['audio_s']:.2f}s audio · "
          f"{report['generation_s']:.2f}s generation · RTF {report['rtf']:.3f}")


def main():
    args = arguments(sys.argv[1:])
    try:
        execute(args)
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"pacespeech: {exc}")


if __name__ == "__main__":
    main()
