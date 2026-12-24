#!/usr/bin/env python3
"""Score PaceTranscribe text against captions or validate a segments.jsonl v1 sidecar."""

import argparse
import html
import json
import re
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path

SAMPLE_RATE = 16_000
EN_FILLERS = set("ah eh er erm hm hmm mhm mm uh um uhh umm".split())
EN_NUMBERS = set("""
    zero one two three four five six seven eight nine ten eleven twelve thirteen
    fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty
    sixty seventy eighty ninety hundred hundreds thousand thousands million millions
    billion billions trillion trillions first second third fourth fifth sixth seventh
    eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth
    seventeenth eighteenth nineteenth twentieth thirtieth fortieth fiftieth sixtieth
    seventieth eightieth ninetieth hundredth thousandth millionth billionth trillionth
""".split())
ZH_FILLERS = set("啊呃嗯唔欸诶哎喔哦")
SOUND = (
    r"\s*(?:(?:audience|people)\s+)?(?:laugh(?:s|ing|ter)?|applause|clapping|"
    r"music(?: playing)?|cheers?|cheering|cough(?:s|ing)?|silence|"
    r"音乐|音樂|背景音乐|背景音樂|笑声|笑聲|大笑|掌声|掌聲|欢呼|歡呼|静音|靜音)\s*"
)
SOUND_TAG = re.compile(rf"\[{SOUND}\]|\({SOUND}\)|【{SOUND}】", re.IGNORECASE)
EN_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
EN_DIGITS = re.compile(r"\d+(?:st|nd|rd|th|s)?\Z")
CAPTION_TIME = r"(?:\d+:)?\d{2}:\d{2}[.,]\d{3}"
CUE_TIMING = re.compile(rf"^({CAPTION_TIME})\s+-->\s+({CAPTION_TIME})(?:\s|$)")
PROPER_NOUNS = (("Grok Bot", 1.4), ("Claude Code", 2772.9))


def surface(text):
    return unicodedata.normalize("NFKC", text).casefold()


def normalize(text, lang):
    text = SOUND_TAG.sub(" ", surface(text)).replace("♪", " ").replace("♫", " ")
    if lang == "en":
        text = re.sub(r"\b(?:uh|mm)[\s-]+huh\b", " ", text.replace("’", "'"))
        return [
            token for token in EN_TOKEN.findall(text)
            if token not in EN_FILLERS and token not in EN_NUMBERS and not EN_DIGITS.fullmatch(token)
        ]

    try:
        from opencc import OpenCC
    except ImportError as exc:
        raise ValueError("Chinese scoring needs opencc-python-reimplemented==0.1.7") from exc
    text = OpenCC("t2s").convert(text)
    return "".join(
        char for char in text
        if char not in ZH_FILLERS and not char.isspace() and not char.isdecimal()
        and not unicodedata.category(char).startswith("P")
    )


def edit_distance(reference, hypothesis):
    """Exact Levenshtein distance using one bit per token in the shorter input."""
    if len(reference) > len(hypothesis):
        reference, hypothesis = hypothesis, reference
    if not reference:
        return len(hypothesis)

    positions = defaultdict(int)
    for index, token in enumerate(reference):
        positions[token] |= 1 << index

    distance = len(reference)
    last_bit = 1 << (distance - 1)
    mask = (last_bit << 1) - 1
    positive, negative = mask, 0
    for token in hypothesis:
        matches = positions.get(token, 0)
        vertical = matches | negative
        horizontal = (((matches & positive) + positive) ^ positive) | matches
        upward = negative | ~(horizontal | positive)
        downward = positive & horizontal
        distance += bool(upward & last_bit) - bool(downward & last_bit)
        upward = (upward << 1) | 1
        downward <<= 1
        positive = (downward | ~(vertical | upward)) & mask
        negative = upward & vertical
    return distance


def timestamp_ms(value):
    fields = value.replace(",", ".").split(":")
    seconds, milliseconds = fields[-1].split(".")
    total = int(seconds) + 60 * int(fields[-2])
    if len(fields) == 3:
        total += 3600 * int(fields[0])
    return total * 1000 + int(milliseconds)


def contained(start, end, bounds):
    return bounds is None or (bounds[0] <= start < bounds[1] and end <= bounds[1])


def read_json3(raw, bounds):
    captions = []
    for event in json.loads(raw)["events"]:
        segments = event.get("segs", [])
        if not segments:
            continue
        start = event["tStartMs"]
        end = start + event.get("dDurationMs", 0)
        if bounds is not None and any("tOffsetMs" in segment for segment in segments):
            segments = [
                segment for segment in segments
                if bounds[0] <= start + segment.get("tOffsetMs", 0) < bounds[1]
            ]
        elif not contained(start, end, bounds):
            continue
        captions.append("".join(segment.get("utf8", "") for segment in segments))
    return " ".join(captions)


def read_cues(raw, bounds):
    captions = []
    previous = []
    previous_end = 0
    previous_rolling = False
    for block in re.split(r"\n[ \t]*\n", raw):
        lines = block.splitlines()
        for index, line in enumerate(lines):
            timing = CUE_TIMING.match(line.strip())
            if timing is not None:
                break
        else:
            continue
        start, end = map(timestamp_ms, timing.groups())
        if not contained(start, end, bounds):
            continue

        body = " ".join(lines[index + 1:])
        rolling = bool(re.search(rf"<{CAPTION_TIME}>", body)) or "align:start position:0%" in line
        words = html.unescape(re.sub(r"<[^>]+>", "", body)).split()
        overlap = 0
        if words and (start < previous_end or rolling or previous_rolling):
            for length in range(min(len(previous), len(words)), 0, -1):
                if previous[-length:] == words[:length]:
                    overlap = length
                    break
        captions.extend(words[overlap:])
        previous, previous_end, previous_rolling = words, end, rolling
    return " ".join(captions)


def read_reference(path, bounds):
    raw = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix in {".json3", ".json"}:
        return read_json3(raw, bounds)
    if suffix in {".vtt", ".srt"}:
        return read_cues(raw, bounds)
    if suffix != ".txt":
        raise ValueError(f"unsupported subtitle format: {suffix}")
    if bounds is not None:
        raise ValueError("--ref-range requires timed subtitles")
    return raw


def proper_noun_results(reference, hypothesis, bounds):
    reference, hypothesis = surface(reference), surface(hypothesis)
    results = []
    for name, anchor in PROPER_NOUNS:
        if bounds is not None and not bounds[0] <= anchor * 1000 < bounds[1]:
            continue
        first, second = name.casefold().split()
        pattern = re.compile(rf"(?<![a-z0-9]){first}\s+{second}(?![a-z0-9])")
        reference_hits = len(pattern.findall(reference))
        hypothesis_hits = len(pattern.findall(hypothesis))
        results.append({
            "name": name, "anchor_s": anchor, "reference_hits": reference_hits,
            "hypothesis_hits": hypothesis_hits, "present": hypothesis_hits > 0,
        })
    return results


def sample_count(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono signed 16-bit PCM")
        return wav.getnframes()


def validate_segments(path, n_samples):
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    end = count = 0
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            location = f"{path}:{line_no}"
            try:
                segment = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON ({exc.msg})") from exc
            if not isinstance(segment, dict):
                raise ValueError(f"{location}: expected a JSON object")
            for field in ("schema_version", "index", "sample_rate_hz", "start_sample", "end_sample"):
                if type(segment.get(field)) is not int:
                    raise ValueError(f"{location}: {field} must be an integer")
            if segment["schema_version"] != 1 or segment["sample_rate_hz"] != SAMPLE_RATE:
                raise ValueError(f"{location}: expected v1 with sample_rate_hz={SAMPLE_RATE}")
            if not isinstance(segment.get("text"), str):
                raise ValueError(f"{location}: text must be a string")
            if segment["index"] != count:
                raise ValueError(f"{location}: expected index {count}, got {segment['index']}")
            if segment["start_sample"] != end:
                raise ValueError(f"{location}: expected start_sample {end}, got {segment['start_sample']}")
            if not end < segment["end_sample"] <= n_samples:
                raise ValueError(f"{location}: end_sample must be in ({end}, {n_samples}]")
            end = segment["end_sample"]
            count += 1
    if end != n_samples:
        raise ValueError(f"{path}: coverage ends at {end}, expected {n_samples}")
    return {"path": str(path), "schema_version": 1, "segments": count,
            "sample_rate_hz": SAMPLE_RATE, "n_samples": n_samples, "valid": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("en", "zh"))
    parser.add_argument("--ref", type=Path, help="Reference TXT, JSON3, VTT or SRT")
    parser.add_argument("--hyp", type=Path, help="Raw ASR transcript TXT")
    parser.add_argument("--ref-range", nargs=2, metavar=("START_S", "END_S"), type=float,
                        help="For slices, keep timed words or whole cues in the given half-open range")
    parser.add_argument("--proper-nouns", action="store_true", help="Check the two Chinese benchmark names")
    parser.add_argument("--segments", type=Path, help="Validate a segments.jsonl v1 file")
    samples = parser.add_mutually_exclusive_group()
    samples.add_argument("--n-samples", type=int, help="Expected PCM frame count for --segments")
    samples.add_argument("--wav", type=Path, help="Get the frame count for --segments from a PCM WAV")
    parser.add_argument("--output", type=Path, help="Write JSON to this path (defaults to stdout)")
    args = parser.parse_args()

    scoring = any(value is not None for value in (args.lang, args.ref, args.hyp))
    has_sample_count = args.n_samples is not None or args.wav is not None
    if not scoring and args.segments is None:
        parser.error("provide --lang, --ref and --hyp, or --segments")
    if scoring and not all((args.lang, args.ref, args.hyp)):
        parser.error("scoring requires --lang, --ref and --hyp")
    if bool(args.segments) != has_sample_count:
        parser.error("--segments requires --n-samples or --wav, and vice versa")
    if args.proper_nouns and args.lang != "zh":
        parser.error("--proper-nouns requires --lang zh")
    bounds = None
    if args.ref_range is not None:
        start, end = args.ref_range
        if not scoring or not 0 <= start < end < float("inf"):
            parser.error("--ref-range requires scoring and finite 0 <= START_S < END_S")
        bounds = (round(start * 1000), round(end * 1000))

    result = {}
    try:
        if scoring:
            reference = read_reference(args.ref, bounds)
            hypothesis = args.hyp.read_text(encoding="utf-8-sig")
            ref_units = normalize(reference, args.lang)
            hyp_units = normalize(hypothesis, args.lang)
            if not ref_units:
                raise ValueError("no reference units after normalization")
            edits = edit_distance(ref_units, hyp_units)
            result.update(language=args.lang, reference=str(args.ref), hypothesis=str(args.hyp),
                          reference_range_s=args.ref_range, metric="WER" if args.lang == "en" else "CER",
                          edits=edits, reference_units=len(ref_units), hypothesis_units=len(hyp_units),
                          error_rate=edits / len(ref_units), error_percent=100 * edits / len(ref_units))
            if args.proper_nouns:
                result["proper_nouns"] = proper_noun_results(reference, hypothesis, bounds)
        if args.segments is not None:
            frames = sample_count(args.wav) if args.wav is not None else args.n_samples
            result["segments_validation"] = validate_segments(args.segments, frames)
        output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding="utf-8")
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
