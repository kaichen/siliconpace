import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { homedir, networkInterfaces } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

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

// Optional last resort. Keep provider credentials out of child processes,
// and speech content out of argv and diagnostic output.
const root = fileURLToPath(new URL('../../', import.meta.url));
const binary = join(root, 'build', 'paceapi');
let running = false;

async function direct(args, input, timeoutMs, signal) {
  if (running) throw new Error('Local speech fallback is busy.');
  if (typeof input !== 'string' && !(input instanceof Uint8Array)) throw new Error('Invalid speech input.');
  const timeout = AbortSignal.timeout(timeoutMs);
  const stop = signal ? AbortSignal.any([timeout, signal]) : timeout;
  stop.throwIfAborted();
  running = true;
  try {
    const env = {};
    for (const key of ['HOME', 'PATH', 'TMPDIR', 'USER', 'LANG', 'LC_ALL']) {
      if (process.env[key]) env[key] = process.env[key];
    }
    const child = spawn(binary, ['--direct', ...args, '--batch-size', '4'], {
      cwd: root, env, detached: true, stdio: ['pipe', 'pipe', 'ignore'],
    });
    const chunks = [];
    let killTimer, failed = false;
    function terminate() {
      if (!child.pid || killTimer) return;
      child.kill('SIGTERM'); // Let PaceAPI cancel workers and remove temporary files.
      killTimer = setTimeout(() => {
        try { process.kill(-child.pid, 'SIGKILL'); } catch { /* Already exited. */ }
      }, 1500);
    }
    function fail() {
      failed = true;
      terminate();
    }
    stop.addEventListener('abort', terminate, { once: true });
    try {
      const code = await new Promise(resolve => {
        child.once('error', fail);
        child.once('close', resolve);
        child.stdout.on('data', chunk => chunks.push(chunk));
        child.stdout.once('error', fail);
        child.stdin.once('error', fail);
        child.stdin.end(input);
      });
      stop.throwIfAborted();
      if (failed || code !== 0) throw new Error('Local speech fallback failed.');
      return Buffer.concat(chunks);
    } finally {
      stop.removeEventListener('abort', terminate);
      clearTimeout(killTimer);
    }
  } finally {
    running = false;
  }
}

function registerVoice(api, config, offline) {
  const id = offline ? 'siliconpace-local' : 'paceapi';
  api.registerSpeechProvider({
    id, label: offline ? 'SiliconPace (direct)' : 'PaceAPI',
    defaultModel: 'pacespeech', autoSelectOrder: offline ? 1000 : 1,
    isConfigured: () => existsSync(offline ? binary : apiKeyPath()),
    async synthesize({ text, target, signal, timeoutMs = 60000 }) {
      const voiceNote = target === 'voice-note';
      const format = voiceNote ? 'opus' : 'mp3';
      let audioBuffer;
      if (offline) {
        audioBuffer = await direct(['speech', '--format', format], text, timeoutMs, signal);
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
    async transcribeAudio({ buffer, language, signal, timeoutMs = 90000 }) {
      const lang = language?.trim().toLowerCase().split(/[-_]/)[0] || 'auto';
      let text;
      if (offline) {
        if (!/^(auto|[a-z]{2,3})$/.test(lang)) throw new Error('Invalid language.');
        const result = await direct(['transcriptions', '--language', lang], buffer, timeoutMs, signal);
        text = result.toString('utf8');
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
