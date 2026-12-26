import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { homedir, networkInterfaces, tmpdir } from 'node:os';
import { join } from 'node:path';
import { decode, encode, Engines } from './engines.mjs';

const apiKeyPath = () => join(homedir(), '.config/siliconpace/api.key');

// Only the local daemon should receive this machine's bearer key. Never
// inherit a model provider's cloud credentials, base URL or redirects.
async function post(config, route, body, timeoutMs) {
  const { host = '127.0.0.1', port = 8765 } = config;
  const local = Object.values(networkInterfaces()).flat()
    .some(ip => ip.family === 'IPv4' && ip.address === host);
  if (!local || !Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('PaceAPI must be on this Mac.');
  }
  const key = (await readFile(apiKeyPath(), 'utf8')).trim();
  const headers = { Authorization: 'Bearer ' + key };
  if (typeof body === 'string') headers['Content-Type'] = 'application/json';
  const response = await fetch(`http://${host}:${port}/v1/audio/${route}`, {
    method: 'POST', headers, body, redirect: 'error', signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`PaceAPI ${route} failed (HTTP ${response.status}).`);
  }
  return response;
}

// Optional last resort when the daemon and the existing providers all
// fail. Reuse the installed engines without a second resident worker.
let running = false;
async function direct(signal, work) {
  if (running) throw new Error('Local speech fallback is busy.');
  running = true;
  const engines = new Engines({ batchSize: '4' });
  let dir;
  try {
    dir = await mkdtemp(join(tmpdir(), 'paceapi-local-'));
    signal.throwIfAborted();
    return await work(engines, dir);
  } finally {
    engines.close();
    running = false;
    if (dir) await rm(dir, { recursive: true, force: true });
  }
}

function registerVoice(api, config, offline) {
  const id = offline ? 'siliconpace-local' : 'paceapi';
  api.registerSpeechProvider({
    id, label: offline ? 'SiliconPace (direct)' : 'PaceAPI',
    defaultModel: 'pacespeech', autoSelectOrder: offline ? 1000 : 1,
    isConfigured: () => offline || existsSync(apiKeyPath()),
    async synthesize({ text, target, timeoutMs = 60000 }) {
      const voiceNote = target === 'voice-note';
      const format = voiceNote ? 'opus' : 'mp3';
      let audioBuffer;
      if (offline) {
        const signal = AbortSignal.timeout(timeoutMs);
        audioBuffer = await direct(signal, async (engines, dir) => {
          const { wav } = await engines.speech({ text, language: 'auto', seed: 42 }, dir, signal);
          return readFile(await encode(wav, format, 1, dir, signal));
        });
      } else {
        const body = JSON.stringify({ model: 'pacespeech', input: text, response_format: format });
        const response = await post(config, 'speech', body, timeoutMs);
        audioBuffer = Buffer.from(await response.arrayBuffer());
      }
      if (!audioBuffer.length || (voiceNote && audioBuffer.toString('ascii', 0, 4) !== 'OggS')) {
        throw new Error('Invalid synthesized audio.');
      }
      return { audioBuffer, outputFormat: format, fileExtension: voiceNote ? '.ogg' : '.mp3',
        voiceCompatible: voiceNote };
    },
  });
  api.registerMediaUnderstandingProvider({
    id, capabilities: ['audio'], defaultModels: { audio: 'pacetranscribe' },
    resolveAuth: () => ({ kind: 'none', source: offline ? 'Local engine' : 'PaceAPI private key file' }),
    async transcribeAudio({ buffer, language, timeoutMs = 90000 }) {
      const lang = language?.trim().toLowerCase().split(/[-_]/)[0] || 'auto';
      let text;
      if (offline) {
        const signal = AbortSignal.timeout(timeoutMs);
        text = await direct(signal, async (engines, dir) => {
          const input = join(dir, 'upload');
          await writeFile(input, buffer, { mode: 0o600 });
          const audio = await decode(input, dir, signal);
          const result = await engines.transcribe(audio, lang, dir, signal);
          return result.transcript.text;
        });
      } else {
        const form = new FormData();
        form.set('model', 'pacetranscribe');
        form.set('language', lang);
        form.set('file', new Blob([buffer]), 'audio');
        const response = await post(config, 'transcriptions', form, timeoutMs);
        text = (await response.json()).text;
      }
      if (!text?.trim()) throw new Error('No speech recognized.');
      return { text, model: 'pacetranscribe' };
    },
  });
}

export default {
  id: 'paceapi',
  name: 'PaceAPI',
  register(api) {
    const config = api.pluginConfig ?? {};
    registerVoice(api, config, false);
    if (config.directFallback) registerVoice(api, config, true);
  },
};
