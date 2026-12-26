import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { access, open, readFile, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

export const root = fileURLToPath(new URL('../../', import.meta.url));
const asr = join(root, 'build/pacetranscribe');
const model = join(root, 'models/cohere-transcribe-2-q8_0.gguf');
const python = join(root, 'apps/pacespeech/.venv/bin/python');
const maxSeconds = 7200;

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export const formats = {
  wav:  ['audio/wav', '-c:a', 'pcm_s16le', '-f', 'wav'],
  mp3:  ['audio/mpeg', '-c:a', 'libmp3lame', '-b:a', '128k', '-f', 'mp3'],
  opus: ['audio/ogg', '-c:a', 'libopus', '-b:a', '64k', '-f', 'ogg'],
  pcm:  ['audio/pcm', '-ar', '24000', '-f', 's16le'],
  flac: ['audio/flac', '-f', 'flac'],
  aac:  ['audio/aac', '-c:a', 'aac', '-b:a', '128k', '-f', 'adts'],
};

async function command(binary, args, signal, input = 'ignore') {
  signal.throwIfAborted();
  const proc = spawn(binary, args, { cwd: root, stdio: [input, 'ignore', 'pipe'] });
  const kill = () => proc.kill('SIGKILL');
  signal.addEventListener('abort', kill, { once: true });
  let stderr = '';
  proc.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-4096); });
  try {
    const [code] = await once(proc, 'close');
    signal.throwIfAborted();
    return code === 0 ? null : stderr || 'unknown error';
  } finally {
    signal.removeEventListener('abort', kill);
  }
}

// Accept only a bounded, canonical PCM header with one terminal data chunk.
// A LIST or JUNK chunk is common in existing FFmpeg exports. Everything else
// goes through the isolated decoder. The ASR worker also enforces --pcm-only.
async function pcmBytes(file) {
  const header = Buffer.alloc(4096);
  const { bytesRead } = await file.read(header, 0, header.length, 0);
  const size = (await file.stat()).size;
  const tag = offset => header.toString('latin1', offset, offset + 4);
  if (bytesRead < 44 || tag(0) !== 'RIFF' || header.readUInt32LE(4) + 8 !== size ||
      tag(8) !== 'WAVE' || tag(12) !== 'fmt ' || header.readUInt32LE(16) !== 16 ||
      header.readUInt16LE(20) !== 1 || header.readUInt16LE(22) !== 1 ||
      header.readUInt32LE(24) !== 16000 || header.readUInt32LE(28) !== 32000 ||
      header.readUInt16LE(32) !== 2 || header.readUInt16LE(34) !== 16) return;
  for (let pos = 36; pos + 8 <= bytesRead;) {
    const length = header.readUInt32LE(pos + 4);
    if (tag(pos) === 'data' && length % 2 === 0 && pos + 8 + length === size) return length;
    if (tag(pos) !== 'LIST' && tag(pos) !== 'JUNK') return;
    pos += 8 + length + (length % 2);
  }
}

function duration(bytes) {
  const seconds = bytes / 32000;
  if (seconds <= 0) throw new ApiError(400, 'Audio is empty.');
  if (seconds > maxSeconds) throw new ApiError(413, 'Audio exceeds two hours.');
  return seconds;
}

// FFmpeg gets a seekable descriptor (including for MP4) and no URL/file protocol.
export async function decode(input, dir, signal) {
  const file = await open(input, 'r');
  const wav = join(dir, 'input.wav');
  try {
    signal.throwIfAborted();
    const bytes = await pcmBytes(file);
    if (bytes !== undefined) return { wav: input, seconds: duration(bytes) };
    const error = await command('ffmpeg', [
      '-nostdin', '-v', 'error', '-xerror', '-protocol_whitelist', 'fd', '-i', 'fd:',
      '-map', '0:a:0', '-t', String(maxSeconds + 1), '-ac', '1', '-ar', '16000',
      '-c:a', 'pcm_s16le', '-bitexact', wav,
    ], signal, file.fd);
    if (error) throw new ApiError(400, 'Cannot decode this audio file.');
  } finally {
    await file.close();
  }
  // -bitexact writes a standard 44-byte PCM header without encoder metadata.
  return { wav, seconds: duration((await stat(wav)).size - 44) };
}

// Keep each pitch-preserving stage in the range 0.5..2.
function tempo(speed) {
  return speed === 1 ? [] : ['-af', `atempo=${Math.sqrt(speed)},atempo=${Math.sqrt(speed)}`];
}

export async function encode(path, format, speed, dir, signal) {
  if (format === 'wav' && speed === 1) return path;
  const out = join(dir, 'output.' + format);
  const error = await command('ffmpeg', [
    '-nostdin', '-v', 'error', '-i', path, ...tempo(speed), ...formats[format].slice(1), out,
  ], signal);
  if (error) throw new ApiError(500, 'Audio encoding failed.');
  return out;
}

// One encoder for the entire utterance preserves resampler state, codec
// delay and the Ogg sequence across arbitrary PCM and sentence boundaries.
export async function streamAudio(synthesize, format, speed, signal, write) {
  signal.throwIfAborted();
  const options = format === 'opus' ? ['-page_duration', '20000'] :
    format === 'mp3' ? ['-write_xing', '0', '-id3v2_version', '0'] : [];
  const child = spawn('ffmpeg', [
    '-nostdin', '-v', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1',
    '-probesize', '32', '-analyzeduration', '0', '-i', 'pipe:0', ...tempo(speed),
    ...formats[format].slice(1), ...options, '-flush_packets', '1', 'pipe:1',
  ], { stdio: ['pipe', 'pipe', 'ignore'] });
  const failure = new AbortController();
  const active = AbortSignal.any([signal, failure.signal]);
  const stop = () => child.kill('SIGKILL');
  active.addEventListener('abort', stop, { once: true });
  child.stdin.on('error', err => failure.abort(err));

  async function send() {
    await synthesize(active, bytes => new Promise((resolve, reject) => {
      child.stdin.write(bytes, err => err ? reject(err) : resolve());
    }));
    child.stdin.end();
  }
  async function receive() {
    let received = false;
    for await (const chunk of child.stdout) {
      active.throwIfAborted();
      await write(chunk);
      received = true;
    }
    if (!received) throw new Error('No encoded audio.');
  }

  const completed = once(child, 'close').then(([code]) => {
    if (code !== 0) throw new Error('Audio encoder exited.');
  });
  const jobs = [completed, send(), receive()];
  try {
    await Promise.all(jobs);
    active.throwIfAborted();
  } catch (err) {
    failure.abort(err);
    await Promise.allSettled(jobs);
    signal.throwIfAborted();
    throw err;
  } finally {
    active.removeEventListener('abort', stop);
  }
}

// A Full clip spans up to 35 s. Estimate pack width from 30 s of usable
// audio per clip; the native scheduler still decides the actual device split.
export function schedule(seconds, aneDir, pace = 'balanced', available = process.availableMemory()) {
  const slots = Math.max(2, Math.ceil(seconds / 30));
  if (!aneDir || seconds <= 35) {
    return { ane: false, enc_batch: seconds <= 35 ? 1 : Math.min(8, slots), dec_batch: Math.min(24, slots) };
  }
  // Keep small jobs wide enough to overlap Core ML's first load. With a
  // longer queue, narrow packs reduce contention during concurrent decoding.
  const pack = slots <= 12 ? Math.min(5, slots - 1) : slots <= 24 ? 2 : 4;
  // The 48-slot Full Q8 worker peaked near 2 GiB. Only widen under
  // explicit max pacing, with room for the full job at admission time.
  const wide = pace === 'max' && slots >= 48 && available >= 2 * 1024 ** 3;
  return { ane: true, enc_batch: pack, dec_batch: wide ? 48 : Math.min(32, slots) };
}

// The server owns one inference lane. A cancelled or desynchronized worker
// must exit before it can supply any more replies. Its peer stays warm.
class JsonWorker {
  constructor(binary, args, options = {}) {
    this.binary = binary;
    this.args = args;
    this.options = options;
    this.sequence = 0;
  }

  get loaded() {
    return Boolean(this.ready && this.child?.exitCode === null && this.child.signalCode === null);
  }

  close() {
    this.ready = false;
    this.child?.kill('SIGKILL');
    this.child = undefined;
  }

  async read(signal) {
    const { value, done } = await this.lines.next();
    signal.throwIfAborted();
    if (done) throw new Error('Audio worker exited.');
    return JSON.parse(value);
  }

  async start(signal = new AbortController().signal) {
    signal.throwIfAborted();
    if (this.loaded) return;
    const child = spawn(this.binary, this.args, {
      cwd: root, stdio: ['pipe', 'pipe', 'inherit'], ...this.options,
    });
    this.child = child;
    this.lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
    child.on('error', () => child.stdout.destroy());
    child.stdin.on('error', () => child.kill());
    const startup = AbortSignal.any([signal, AbortSignal.timeout(120_000)]);
    const stop = () => this.close();
    startup.addEventListener('abort', stop, { once: true });
    try {
      const ready = await this.read(startup);
      if (ready.status !== 'ready') throw new Error('Audio worker failed to initialize.');
      this.ready = true;
    } catch (err) {
      this.close();
      throw err;
    } finally {
      startup.removeEventListener('abort', stop);
    }
  }

  async request(payload, signal, audio) {
    await this.start(signal);
    signal.throwIfAborted();
    const id = ++this.sequence;
    const stop = () => this.close();
    signal.addEventListener('abort', stop, { once: true });
    try {
      this.child.stdin.write(JSON.stringify({ ...payload, id }) + '\n');
      for (;;) {
        const reply = await this.read(signal);
        if (reply.id !== id) throw new Error('Audio worker ID mismatch.');
        if (reply.status === 'complete' || reply.status === 'error') return reply;
        if (reply.status !== 'audio' || !audio || reply.sample_rate !== 44100) {
          throw new Error('Unexpected audio worker reply.');
        }
        await audio(Buffer.from(reply.pcm, 'base64'));
        signal.throwIfAborted();
      }
    } catch (err) {
      this.close();
      signal.throwIfAborted();
      throw err;
    } finally {
      signal.removeEventListener('abort', stop);
    }
  }
}

export class Engines {
  constructor({ pace = 'balanced', batchSize = 'auto', aneDir, asrModel = model,
    speechModel = join(root, 'models/ming-3.0-tts-0.5b'), precision = 'q8' } = {}) {
    this.asrModel = resolve(asrModel);
    this.speechModel = resolve(speechModel);
    this.precision = precision;
    this.pace = pace;
    this.aneDir = aneDir && resolve(aneDir);
    this.tts = new JsonWorker(python, [
      '-B', '-m', 'apps.pacespeech', 'worker', '--model', this.speechModel,
      '--precision', precision,
      '--batch-size', batchSize, '--pace', pace,
    ], { env: { ...process.env, HF_HUB_OFFLINE: '1',
      SILICONPACE_PACE_LIB: join(root, 'build/libsiliconpace_pace.dylib') } });
    this.asr = new JsonWorker(asr, [
      'worker', '--model', this.asrModel, '--transcript-mode', 'verbatim', '--profile', 'throughput',
      '--pace', pace, '--segments', '--pcm-only',
      ...(this.aneDir ? ['--ane-adaptive', '--ane-model-dir', this.aneDir] : ['--no-ane']),
    ]);
  }

  get loaded() { return this.tts.loaded; }
  get transcriptionLoaded() { return this.asr.loaded; }

  async check() {
    await Promise.all([access(asr), access(this.asrModel), access(python),
      access(join(this.speechModel, this.precision, 'model.safetensors'))
        .catch(() => access(join(this.speechModel, 'model.safetensors'))),
      access(join(root, 'build/libsiliconpace_pace.dylib'))]);
    if (this.aneDir) {
      await access(join(this.aneDir, 'encoder-m3500.mlmodelc'));
      await access(join(this.aneDir, 'encoder-m3500.json'));
    }
  }

  async start() {
    try {
      await Promise.all([this.tts.start(), this.asr.start()]);
    } catch (err) {
      this.close();
      throw err;
    }
  }

  close() {
    this.tts.close();
    this.asr.close();
  }

  async speech(payload, dir, signal, audio) {
    const output = join(dir, 'result');
    const reply = await this.tts.request({
      ...payload, output_dir: output, stream: Boolean(audio),
    }, signal, audio);
    if (reply.status !== 'complete') {
      if (reply.error?.startsWith('Invalid Ming voice name')) throw new ApiError(400, 'Invalid Ming voice.');
      throw new ApiError(500, 'Speech synthesis failed.');
    }
    return { wav: join(output, 'speech.wav'), seconds: reply.audio_s };
  }

  async transcribe({ wav, seconds }, language, dir, signal) {
    const output = join(dir, 'result');
    const reply = await this.asr.request({
      input: wav, output_dir: output, language, ...schedule(seconds, this.aneDir, this.pace),
    }, signal);
    if (reply.status !== 'complete') {
      if (reply.error?.includes('unsupported language:')) throw new ApiError(400, 'Unsupported language.');
      throw new ApiError(500, 'Transcription failed.');
    }
    const text = (await readFile(join(output, 'transcript.txt'), 'utf8')).trim();
    const rows = (await readFile(join(output, 'segments.jsonl'), 'utf8')).trim().split('\n');
    const segments = rows.map(line => {
      const s = JSON.parse(line);
      return { id: s.index, start: s.start_sample / s.sample_rate_hz,
        end: s.end_sample / s.sample_rate_hz, text: s.text };
    });
    const run = JSON.parse(await readFile(join(output, 'run.json'), 'utf8'));
    const core = run.coreml_encoder;
    return {
      transcript: { text, task: 'transcribe', language, duration: segments.at(-1).end, segments },
      timing: { startup: run.timing_ms.startup, ane_load: core?.load_ms ?? 0,
        ane: core?.service_span_ms ?? 0, wait: run.pace.wait_ms },
      aneChunks: core?.coreml_jobs ?? 0, aneReused: core?.reused ?? false,
      decoderSlots: run.requested_dec_batch,
    };
  }
}
