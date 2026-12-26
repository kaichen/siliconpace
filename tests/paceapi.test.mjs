import assert from 'node:assert/strict';
import { once } from 'node:events';
import { chmod, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import openclaw from '../apps/paceapi/openclaw.mjs';
import { apiKey, createApi } from '../apps/paceapi/server.mjs';
import { schedule } from '../apps/paceapi/engines.mjs';

const speech = '/v1/audio/speech';
const asr = '/v1/audio/transcriptions';
const headers = { Authorization: 'Bearer test' };
const payload = { model: 'pacespeech', input: '早上好。', voice: '灵小柔', response_format: 'wav' };

function audio() {
  const data = Buffer.alloc(44 + 44100 * 2);
  data.write('RIFF');
  data.writeUInt32LE(data.length - 8, 4);
  data.write('WAVEfmt ', 8);
  data.writeUInt32LE(16, 16);
  data.writeUInt16LE(1, 20);
  data.writeUInt16LE(1, 22);
  data.writeUInt32LE(44100, 24);
  data.writeUInt32LE(88200, 28);
  data.writeUInt16LE(2, 32);
  data.writeUInt16LE(16, 34);
  data.write('data', 36);
  data.writeUInt32LE(data.length - 44, 40);
  return data;
}

async function fixture(t, overrides = {}, options) {
  const jobs = [];
  const server = createApi({
    loaded: true,
    async speech(request, dir) {
      jobs.push({ request, dir });
      const wav = join(dir, 'test.wav');
      await writeFile(wav, audio());
      return { wav, seconds: 1 };
    },
    async transcribe({ wav, seconds }, language, dir) {
      jobs.push({ dir });
      const pcm = await readFile(wav);
      assert.equal(pcm.readUInt32LE(24), 16000);
      assert.equal(pcm.readUInt16LE(22), 1);
      assert.equal(seconds, 1);
      return { transcript: { text: '早上好。', language, duration: seconds,
        segments: [{ id: 0, start: 0, end: seconds, text: '早上好。' }] },
      timing: { startup: 10, wait: 3, ane: 0 }, aneChunks: 0 };
    },
    ...overrides,
  }, 'test', options);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(async () => {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  });
  const base = 'http://127.0.0.1:' + server.address().port;
  function say(extra = {}, opts = {}) {
    return fetch(base + speech, { method: 'POST',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...payload, ...extra }), ...opts });
  }
  function hear(file, format, extras = {}) {
    const body = new FormData();
    body.set('file', new Blob([file]), '../../escape.wav');
    for (const [k, v] of Object.entries({ model: 'pacetranscribe', language: 'zh',
      response_format: format, ...extras })) body.set(k, v);
    return fetch(base + asr, { method: 'POST', headers, body });
  }
  return { jobs, say, hear, base };
}

test('auth, model discovery and parameter errors happen before inference', async t => {
  const { say, hear, jobs, base } = await fixture(t);
  assert.equal((await say({}, { headers: {} })).status, 401);
  assert.equal((await fetch(base + '/v1/models')).status, 401);
  const models = await (await fetch(base + '/v1/models', { headers })).json();
  assert.deepEqual(models.data.map(m => m.id), ['pacespeech', 'pacetranscribe']);
  for (const change of [{ model: '../../bad' }, { speed: -1 }, { instructions: 'soft' },
    { input: ' ' }, { output_dir: '/tmp' }, { seed: true }, { response_format: 'constructor' }]) {
    const res = await say(change);
    assert.equal(res.status, 400);
    assert.equal((await res.json()).error.type, 'invalid_request_error');
  }
  assert.equal((await say({ input: 'a'.repeat(70000) })).status, 413);
  assert.equal((await hear(audio(), 'text', { prompt: 'unsupported' })).status, 400);
  assert.equal((await hear('bad audio', 'json')).status, 400);
  const malformed = await fetch(base + asr, {
    method: 'POST', headers: { ...headers, 'Content-Type': 'multipart/form-data; boundary=test' },
    body: '--test\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\npartial',
  });
  assert.equal(malformed.status, 400);
  assert.equal(jobs.length, 0);
});

test('real WAV, MP3 and Opus flow through the HTTP upload and conversion path', async t => {
  const { say, hear, jobs } = await fixture(t);
  for (const [format, magic] of [['wav', 'RIFF'], ['mp3', 'ID3'], ['opus', 'OggS']]) {
    const r = await say({ response_format: format, seed: 0 });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get('cache-control'), 'no-store');
    assert.match(r.headers.get('server-timing'), /infer;dur=/);
    const bytes = Buffer.from(await r.arrayBuffer());
    assert.equal(bytes.subarray(0, magic.length).toString(), magic);
    for (const response of ['json', 'text', 'verbose_json']) {
      const result = await hear(bytes, response);
      assert.equal(result.status, 200);
      if (response === 'text') assert.equal(await result.text(), '早上好。');
      else if (response === 'json') assert.deepEqual(await result.json(), { text: '早上好。' });
      else assert.equal((await result.json()).segments[0].end, 1);
    }
  }
  assert.equal(jobs[0].request.seed, 0);
  assert.equal(new Set(jobs.map(job => job.dir)).size, jobs.length);
  for (const { dir } of jobs.slice(0, -1)) await assert.rejects(stat(dir), { code: 'ENOENT' });
});

test('a full inference lane refuses overload while health stays responsive', async t => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { say, base } = await fixture(t, {
    async speech() { started.resolve(); await release.promise; throw new Error('private text'); },
  }, { slots: 1 });
  const first = say();
  await started.promise;
  const busy = await (await fetch(base + '/health')).json();
  assert.equal(busy.busy, true);
  assert.equal((await say()).status, 429);
  release.resolve();
  const failed = await first;
  assert.equal(failed.status, 500);
  assert.doesNotMatch(await failed.text(), /private text/);
  assert.equal((await say()).status, 500);
});

test('startup keeps one private key and rejects a readable key file', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'pace-test-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'token');
  const key = await apiKey(path);
  assert.equal((await stat(path)).mode & 0o777, 0o600);
  assert.equal(await apiKey(path), key);
  await chmod(path, 0o644);
  await assert.rejects(apiKey(path), /private/);
});

test('short clips bound the arena, long audio can use a prepared ANE model', () => {
  assert.deepEqual(schedule(10, '/pkg'), ['--no-ane', '--enc-batch', '1', '--dec-batch', '2']);
  assert.equal(schedule(4500, undefined)[0], '--no-ane');
  assert.equal(schedule(4500, '/pkg')[0], '--ane-adaptive');
});

test('timed-out inference releases the lane for the next client', async t => {
  let calls = 0;
  const { say } = await fixture(t, {
    async speech(_, dir, signal) {
      if (++calls === 1) {
        await once(signal, 'abort');
        signal.throwIfAborted();
      }
      const wav = join(dir, 'ok.wav');
      await writeFile(wav, audio());
      return { wav, seconds: 1 };
    },
  }, { timeout: 100 });
  assert.equal((await say()).status, 504);
  const next = await say();
  assert.equal(next.status, 200);
  assert.deepEqual(Buffer.from(await next.arrayBuffer()), audio());
});

test('OpenClaw uses the local key, returns voice notes and propagates errors for fallback', async t => {
  const { base, jobs } = await fixture(t);
  const home = await mkdtemp(join(tmpdir(), 'pace-openclaw-'));
  const previous = process.env.HOME;
  t.after(async () => {
    if (previous === undefined) delete process.env.HOME;
    else process.env.HOME = previous;
    await rm(home, { recursive: true, force: true });
  });
  process.env.HOME = home;
  const folder = join(home, '.config', 'siliconpace');
  await mkdir(folder, { recursive: true });
  const key = join(folder, 'api.key');
  await writeFile(key, 'test', { mode: 0o600 });
  const tts = {}, asr = {};
  const pluginConfig = { port: Number(new URL(base).port), directFallback: true };
  openclaw.register({
    pluginConfig,
    registerSpeechProvider(p) { tts[p.id] = p; },
    registerMediaUnderstandingProvider(p) { asr[p.id] = p; },
  });
  const req = { text: '早上好。', target: 'voice-note', apiKey: 'unused cloud credential' };
  const note = await tts.paceapi.synthesize(req);
  assert.equal(note.voiceCompatible, true);
  assert.equal(note.audioBuffer.toString('ascii', 0, 4), 'OggS');
  const transcript = await asr.paceapi.transcribeAudio({ buffer: note.audioBuffer, language: 'zh-CN' });
  assert.deepEqual(transcript, { text: req.text, model: 'pacetranscribe' });
  assert.ok(tts['siliconpace-local'] && asr['siliconpace-local']);
  await writeFile(key, 'rotated');
  await assert.rejects(tts.paceapi.synthesize(req), /HTTP 401/);
  pluginConfig.host = 'example.invalid';
  await assert.rejects(tts.paceapi.synthesize(req), /this Mac/);
  assert.equal(jobs.length, 2);
});
