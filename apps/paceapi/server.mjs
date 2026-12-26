import { execFileSync } from 'node:child_process';
import { randomBytes, timingSafeEqual } from 'node:crypto';
import { once } from 'node:events';
import { createReadStream } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { isIPv4 } from 'node:net';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';

import { ApiError, decode, encode, Engines, formats, streamAudio } from './engines.mjs';
import { parseSpeech, parseTranscription } from './requests.mjs';

const speech = '/v1/audio/speech';
const transcribe = '/v1/audio/transcriptions';
const models = ['pacespeech', 'pacetranscribe'].map(id =>
  ({ id, object: 'model', owned_by: 'siliconpace', created: 0 }));

export async function apiKey(path) {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  try {
    await writeFile(path, randomBytes(32).toString('base64url') + '\n', { flag: 'wx', mode: 0o600 });
  } catch (err) {
    if (err.code !== 'EEXIST') throw err;
  }
  if ((await stat(path)).mode & 0o077) throw new Error('API key file must be private (chmod 600).');
  const key = (await readFile(path, 'utf8')).trim();
  if (!/^[!-~]{32,256}$/.test(key)) throw new Error('Invalid API key file.');
  return key;
}

function json(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(body));
}

function fail(err, req, res) {
  if (res.destroyed) return;
  if (res.headersSent) return res.destroy();
  const code = err instanceof ApiError ? err.status : err.name === 'TimeoutError' ? 504 : 500;
  const message = err instanceof ApiError ? err.message :
    code === 504 ? 'Audio job timed out.' : 'Audio service unavailable.';
  if (code >= 500) console.error('Audio job failed', code, err.code ?? err.name);
  if (!req.complete) res.setHeader('Connection', 'close');
  if (code === 401) res.setHeader('WWW-Authenticate', 'Bearer');
  if (code === 429) res.setHeader('Retry-After', '2');
  const type = code === 401 ? 'authentication_error' : code === 429 ? 'rate_limit_error' :
    code >= 500 ? 'server_error' : 'invalid_request_error';
  json(res, code, { error: { message, type, code } });
}

export function createApi(engines, key, { slots = 4, timeout = 300_000 } = {}) {
  const expected = Buffer.from('Bearer ' + key);
  let pending = 0;
  let busy = false;
  let tail = Promise.resolve();

  // One inference at a time on unified memory. Upload, conversion and
  // response transfer can run alongside the next request's inference.
  async function infer(res, signal, job) {
    const queued = performance.now();
    const previous = tail;
    let release;
    tail = new Promise(done => { release = done; });
    await previous;
    const start = performance.now();
    busy = true;
    try {
      signal.throwIfAborted();
      const wait = (start - queued).toFixed(1);
      const result = await job(start, wait);
      if (res.headersSent) return result;
      const elapsed = (performance.now() - start).toFixed(1);
      res.setHeader('Server-Timing', `queue;dur=${wait}, infer;dur=${elapsed}`);
      return result;
    } finally {
      busy = false;
      release();
    }
  }

  async function handle(req, res) {
    const path = req.url.split('?')[0];
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    if (req.method === 'GET' && path === '/health') {
      return json(res, 200, { status: 'ok', busy, speech_loaded: engines.loaded,
        transcription_loaded: engines.transcriptionLoaded });
    }
    if (req.method === 'GET' && path === '/') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.setHeader('Content-Security-Policy', "default-src 'none'; connect-src 'self'; img-src data:; " +
        "media-src blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'");
      return res.end(await readFile(new URL('index.html', import.meta.url)));
    }
    const header = Buffer.from(req.headers.authorization ?? '');
    if (header.length !== expected.length || !timingSafeEqual(header, expected)) {
      throw new ApiError(401, 'Invalid or missing API key.');
    }
    if (req.method === 'GET' && path === '/v1/models') {
      return json(res, 200, { object: 'list', data: models });
    }
    if (![speech, transcribe].includes(path)) throw new ApiError(404, 'Unknown API endpoint.');
    if (req.method !== 'POST') throw new ApiError(405, 'POST required.');
    if (pending >= slots) throw new ApiError(429, 'Inference queue is full.');
    pending++;
    const client = new AbortController();
    res.once('close', () => client.abort());
    const signal = AbortSignal.any([client.signal, AbortSignal.timeout(timeout)]);
    let dir;
    try {
      dir = await mkdtemp(join(tmpdir(), 'paceapi-'));
      signal.throwIfAborted();
      if (path === speech) {
        const { payload, format, speed, stream } = await parseSpeech(req);
        if (stream) {
          await infer(res, signal, (start, wait) => streamAudio(
            (active, audio) => engines.speech(payload, dir, active, audio), format, speed, signal,
            async chunk => {
              if (!res.headersSent) {
                const first = (performance.now() - start).toFixed(1);
                res.writeHead(200, {
                  'Content-Type': formats[format][0], 'X-SiliconPace-Model': 'pacespeech',
                  'Server-Timing': `queue;dur=${wait}, first_audio;dur=${first}`,
                });
              }
              if (!res.write(chunk)) await once(res, 'drain', { signal });
            },
          ));
          res.end();
          return;
        }
        const { wav, seconds } = await infer(res, signal, () => engines.speech(payload, dir, signal));
        const file = await encode(wav, format, speed, dir, signal);
        res.writeHead(200, {
          'Content-Type': formats[format][0], 'Content-Length': (await stat(file)).size,
          'X-SiliconPace-Model': 'pacespeech',
          [speed === 1 ? 'X-Audio-Seconds' : 'X-Source-Audio-Seconds']: seconds.toFixed(3),
        });
        await pipeline(createReadStream(file), res);
      } else {
        const receiving = performance.now();
        const { input, language, format } = await parseTranscription(req, dir);
        const uploaded = performance.now();
        const source = await decode(input, dir, signal);
        const decoded = performance.now();
        const { transcript: result, timing, aneChunks, aneReused, decoderSlots } =
          await infer(res, signal, () => engines.transcribe(source, language, dir, signal));
        const stages = { upload: uploaded - receiving, decode_audio: decoded - uploaded, ...timing };
        const details = Object.entries(stages).map(([stage, ms]) => stage + ';dur=' + ms.toFixed(1));
        res.setHeader('Server-Timing', [res.getHeader('Server-Timing'), ...details].join(', '));
        res.setHeader('X-SiliconPace-ANE-Chunks', aneChunks);
        if (decoderSlots) res.setHeader('X-SiliconPace-Decoder-Slots', decoderSlots);
        res.setHeader('X-SiliconPace-ANE-Reused', aneReused ? '1' : '0');
        res.setHeader('X-SiliconPace-Model', 'pacetranscribe');
        res.setHeader('X-Audio-Seconds', result.duration.toFixed(3));
        if (format === 'text') {
          res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end(result.text);
        } else {
          json(res, 200, format === 'json' ? { text: result.text } : result);
        }
      }
    } finally {
      pending--;
      if (dir) await rm(dir, { recursive: true, force: true });
    }
  }

  const server = createServer({ requestTimeout: 120_000, headersTimeout: 10_000 }, (req, res) => {
    handle(req, res).catch(err => fail(err, req, res));
  });
  server.maxConnections = 32;
  return server;
}

async function main() {
  const { values } = parseArgs({ options: {
    help: { type: 'boolean', short: 'h' },
    check: { type: 'boolean' },
    host: { type: 'string', default: '127.0.0.1' },
    port: { type: 'string', default: '8765' },
    'key-file': { type: 'string', default: join(homedir(), '.config/siliconpace/api.key') },
    'ane-model-dir': { type: 'string' },
    'asr-model': { type: 'string' },
    'speech-model': { type: 'string' },
    'speech-precision': { type: 'string', default: 'q8' },
    pace: { type: 'string', default: 'balanced' },
    'batch-size': { type: 'string', default: 'auto' },
  } });
  if (values.help) {
    console.log('PaceAPI [--host IP] [--port PORT] [--key-file FILE] [--ane-model-dir DIR]\n' +
      '        [--asr-model FILE] [--speech-model DIR] [--speech-precision q8|q4]\n' +
      '        [--pace eco|balanced|max] [--batch-size auto|1|2|4] [--check]');
    return;
  }
  const { host, pace, 'batch-size': batchSize, 'ane-model-dir': aneDir } = values;
  const port = Number(values.port);
  if (!isIPv4(host) || !/^(127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host)) {
    throw new Error('Use a specific loopback or private LAN address.');
  }
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid TCP port.');
  if (!['eco', 'balanced', 'max'].includes(pace) || !['auto', '1', '2', '4'].includes(batchSize)) {
    throw new Error('Invalid --pace or --batch-size.');
  }
  const precision = values['speech-precision'];
  if (!['q8', 'q4'].includes(precision)) throw new Error('Invalid --speech-precision.');
  const engines = new Engines({ pace, batchSize, aneDir, precision,
    asrModel: values['asr-model'], speechModel: values['speech-model'] });
  await engines.check();
  const protocols = execFileSync('ffmpeg', ['-hide_banner', '-protocols'], { encoding: 'utf8' });
  if (!/^\s*fd\s*$/m.test(protocols)) throw new Error('FFmpeg needs the fd input protocol.');
  const key = await apiKey(values['key-file']);
  if (values.check) return;
  await engines.start();
  const server = createApi(engines, key);
  server.listen(port, host, () => console.log(`SiliconPace listening on http://${host}:${port}`));
  for (const sig of ['SIGTERM', 'SIGINT']) {
    process.once(sig, () => {
      server.close(() => engines.close());
      setTimeout(() => { engines.close(); process.exit(0); }, 30_000).unref();
    });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(err => { console.error(err.message); process.exitCode = 1; });
}
