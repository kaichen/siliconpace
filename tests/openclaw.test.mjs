// Optional gateway checks. Run with node --test tests/openclaw.test.mjs.
import assert from 'node:assert/strict';
import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import openclaw from '../apps/paceapi/openclaw.mjs';

function register(plugin, pluginConfig) {
  const tts = {}, asr = {};
  plugin.register({
    pluginConfig,
    registerSpeechProvider(p) { tts[p.id] = p; },
    registerMediaUnderstandingProvider(p) { asr[p.id] = p; },
  });
  return { tts, asr };
}

async function sandbox(t) {
  const folder = await mkdtemp(join(tmpdir(), 'pace-openclaw-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  return folder;
}

const req = { text: '早上好。', target: 'voice-note', apiKey: 'unused cloud credential' };

test('OpenClaw uses the local key, returns voice notes and propagates errors for fallback', async t => {
  const home = await sandbox(t);
  const previous = process.env.HOME;
  t.after(() => {
    if (previous === undefined) delete process.env.HOME;
    else process.env.HOME = previous;
  });
  process.env.HOME = home;
  const folder = join(home, '.config', 'siliconpace');
  await mkdir(folder, { recursive: true });
  const key = join(folder, 'api.key');
  await writeFile(key, 'test', { mode: 0o600 });
  const fetch = t.mock.method(globalThis, 'fetch', async (url, options) => {
    const request = new Request(url, options);
    assert.equal(request.redirect, 'error');
    if (request.headers.get('authorization') !== 'Bearer test') return new Response(null, { status: 401 });
    if (url === 'http://127.0.0.1:8765/v1/audio/speech') {
      assert.deepEqual(await request.json(), { model: 'pacespeech', input: req.text, response_format: 'opus' });
      return new Response('OggS');
    }
    assert.equal(url, 'http://127.0.0.1:8765/v1/audio/transcriptions');
    const form = await request.formData();
    assert.equal(form.get('model'), 'pacetranscribe');
    assert.equal(form.get('language'), 'zh');
    assert.equal(await form.get('file').text(), 'OggS');
    return Response.json({ text: req.text });
  });
  const config = {};
  const { tts, asr } = register(openclaw, config);
  assert.equal(tts['siliconpace-local'], undefined);
  const note = await tts.paceapi.synthesize(req);
  assert.equal(note.voiceCompatible, true);
  assert.equal(note.audioBuffer.toString(), 'OggS');
  const transcript = await asr.paceapi.transcribeAudio({ buffer: note.audioBuffer, language: 'zh-CN' });
  assert.deepEqual(transcript, { text: req.text, model: 'pacetranscribe' });
  await writeFile(key, 'rotated');
  await assert.rejects(tts.paceapi.synthesize(req), /HTTP 401/);
  config.host = 'example.invalid';
  await assert.rejects(tts.paceapi.synthesize(req), /this Mac/);
  assert.equal(fetch.mock.callCount(), 3);
});

test('direct fallback pipes bytes to the native CLI and releases its lane after cancellation', async t => {
  const root = await sandbox(t);
  const plugin = join(root, 'apps', 'paceapi', 'openclaw.mjs');
  await mkdir(join(root, 'apps', 'paceapi'), { recursive: true });
  await mkdir(join(root, 'build'));
  await copyFile(new URL('../apps/paceapi/openclaw.mjs', import.meta.url), plugin);
  await writeFile(join(root, 'build', 'paceapi'), '#!' + process.execPath + '\n' + `
    const fs = require('node:fs');
    const input = fs.readFileSync(0);
    const args = process.argv.slice(2).join(' ');
    if (input.toString() === 'hold') {
      setInterval(() => {}, 1000);
    } else if (args === '--direct transcriptions --language zh --batch-size 4' &&
               input.equals(Buffer.from([0, 255, 10]))) {
      process.stdout.write('早上好。');
    } else if (input.toString() === '早上好。' && args === '--direct speech --format opus --batch-size 4') {
      process.stdout.write('OggS');
    } else if (args === '--direct speech --format mp3 --batch-size 4') {
      process.stdout.write('ID3');
    } else {
      process.stderr.write('private diagnostic');
      process.exitCode = 1;
    }
  `, { mode: 0o700 });
  const { tts, asr } = register((await import(pathToFileURL(plugin))).default, { directFallback: true });
  const voice = tts['siliconpace-local'], audio = asr['siliconpace-local'];
  assert.ok(voice.isConfigured());
  const held = voice.synthesize({ text: 'hold', timeoutMs: 150 });
  await assert.rejects(audio.transcribeAudio({ buffer: Buffer.alloc(1) }), /busy/);
  await assert.rejects(held, { name: 'TimeoutError' });
  assert.equal((await voice.synthesize(req)).audioBuffer.toString(), 'OggS');
  assert.equal((await voice.synthesize({ text: 'test' })).outputFormat, 'mp3');
  const result = await audio.transcribeAudio({ language: 'zh_TW', buffer: Buffer.from([0, 255, 10]) });
  assert.deepEqual(result, { text: req.text, model: 'pacetranscribe' });
  await assert.rejects(voice.synthesize({ ...req, text: 'fail' }), { message: 'Local speech fallback failed.' });
});
