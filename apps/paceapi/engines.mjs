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

// Keep untrusted input away from the CLI's general-purpose media reader.
// ffmpeg gets a seekable descriptor (including for MP4) and no URL/file protocol.
export async function decode(input, dir, signal) {
  const file = await open(input, 'r');
  const wav = join(dir, 'input.wav');
  try {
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
  const seconds = ((await stat(wav)).size - 44) / 32000;
  if (seconds <= 0) throw new ApiError(400, 'Audio is empty.');
  if (seconds > maxSeconds) throw new ApiError(413, 'Audio exceeds two hours.');
  return { wav, seconds };
}

export async function encode(path, format, speed, dir, signal) {
  if (format === 'wav' && speed === 1) return path;
  const out = join(dir, 'output.' + format);
  // Keep each pitch-preserving stage in the range 0.5..2.
  const filters = speed === 1 ? [] : ['-af', `atempo=${Math.sqrt(speed)},atempo=${Math.sqrt(speed)}`];
  const error = await command('ffmpeg', [
    '-nostdin', '-v', 'error', '-i', path, ...filters, ...formats[format].slice(1), out,
  ], signal);
  if (error) throw new ApiError(500, 'Audio encoding failed.');
  return out;
}

// A Full clip spans up to 35 s. Estimate pack width from 30 s of usable
// audio per clip; the native scheduler still decides the actual device split.
export function schedule(seconds, aneDir) {
  const slots = Math.max(2, Math.ceil(seconds / 30));
  if (!aneDir || seconds <= 35) {
    return ['--no-ane', '--enc-batch', String(seconds <= 35 ? 1 : Math.min(8, slots)),
      '--dec-batch', String(Math.min(24, slots))];
  }
  // For short jobs overlap the initial Metal pack with ANE loading. With a
  // longer queue, narrow packs reduce contention during concurrent decoding.
  const pack = slots <= 12 ? Math.min(5, slots - 1) : slots <= 24 ? 2 : 4;
  return ['--ane-adaptive', '--ane-model-dir', aneDir,
    '--enc-batch', String(pack), '--dec-batch', String(Math.min(32, slots))];
}

export class Engines {
  constructor({ pace = 'balanced', batchSize = 'auto', aneDir } = {}) {
    this.pace = pace;
    this.batchSize = batchSize;
    this.aneDir = aneDir && resolve(aneDir);
  }

  get loaded() {
    return Boolean(this.worker && this.worker.exitCode === null && this.worker.signalCode === null);
  }

  async check() {
    await Promise.all([access(asr), access(model), access(python),
      access(join(root, 'models/ming-3.0-tts-0.5b/model.safetensors')),
      access(join(root, 'build/libsiliconpace_pace.dylib'))]);
    if (this.aneDir) {
      await access(join(this.aneDir, 'encoder-m3500.mlmodelc'));
      await access(join(this.aneDir, 'encoder-m3500.json'));
    }
  }

  async start() {
    if (this.loaded) return;
    const child = spawn(python, [
      '-B', '-m', 'apps.pacespeech', 'worker', '--precision', 'q8',
      '--batch-size', this.batchSize, '--pace', this.pace,
    ], {
      cwd: root, stdio: ['pipe', 'pipe', 'inherit'],
      env: { ...process.env, HF_HUB_OFFLINE: '1',
        SILICONPACE_PACE_LIB: join(root, 'build/libsiliconpace_pace.dylib') },
    });
    this.worker = child;
    this.lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
    child.on('error', () => child.stdout.destroy());
    child.stdin.on('error', () => child.kill());
    const ready = await this.readReply(AbortSignal.timeout(120_000));
    if (ready.status !== 'ready') {
      this.close();
      throw new Error('PaceSpeech failed to initialize.');
    }
  }

  close() {
    this.worker?.kill('SIGKILL');
    this.worker = undefined;
  }

  async readReply(signal) {
    const stop = () => this.close();
    signal.addEventListener('abort', stop, { once: true });
    try {
      signal.throwIfAborted();
      const { value, done } = await this.lines.next();
      signal.throwIfAborted();
      if (done) throw new Error('PaceSpeech worker exited.');
      return JSON.parse(value);
    } catch (err) {
      // Never deliver a delayed response from a cancelled job to another user.
      this.close();
      throw err;
    } finally {
      signal.removeEventListener('abort', stop);
    }
  }

  async speech(payload, dir, signal) {
    await this.start();
    signal.throwIfAborted();
    const output = join(dir, 'result');
    this.worker.stdin.write(JSON.stringify({ ...payload, output_dir: output }) + '\n');
    const reply = await this.readReply(signal);
    if (reply.status !== 'complete') {
      if (reply.error?.startsWith('Invalid Ming voice name')) throw new ApiError(400, 'Invalid Ming voice.');
      throw new ApiError(500, 'Speech synthesis failed.');
    }
    return { wav: join(output, 'speech.wav'), seconds: reply.audio_s };
  }

  async transcribe({ wav, seconds }, language, dir, signal) {
    const output = join(dir, 'result');
    const error = await command(asr, [
      'transcribe', '--model', model, '--input', wav, '--output-dir', output,
      '--language', language, '--transcript-mode', 'verbatim', '--profile', 'throughput',
      '--pace', this.pace, '--segments', ...schedule(seconds, this.aneDir),
    ], signal);
    if (error) {
      if (error.includes('unsupported language:')) throw new ApiError(400, 'Unsupported language.');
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
      timing: { startup: run.timing_ms.startup, ane: core?.service_span_ms ?? 0, wait: run.pace.wait_ms },
      aneChunks: core?.coreml_jobs ?? 0,
    };
  }
}
