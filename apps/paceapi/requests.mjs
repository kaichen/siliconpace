import busboy from 'busboy';
import { createWriteStream } from 'node:fs';
import { join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { ApiError, formats } from './engines.mjs';

const speechFields = new Set(['model', 'input', 'voice', 'instructions', 'language', 'speed', 'seed', 'response_format', 'stream']);
const asrFields = new Set(['model', 'language', 'response_format', 'prompt', 'temperature']);
const maxUpload = 256 * 1024 ** 2;
const maxJSON = 64 * 1024;

function check(valid, message) {
  if (!valid) throw new ApiError(400, message);
}

function bounded(value, limit, field) {
  check(typeof value === 'string' && value.trim() && value.length <= limit, `Invalid ${field}.`);
  return value.trim();
}

export async function parseSpeech(req) {
  if (!/^application\/json(?:;|$)/i.test(req.headers['content-type'] ?? '')) {
    throw new ApiError(415, 'Expected application/json.');
  }
  let bytes = 0;
  const chunks = [];
  if (Number(req.headers['content-length']) > maxJSON) throw new ApiError(413, 'JSON body too large.');
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    bytes += chunk.length;
    if (bytes > maxJSON) throw new ApiError(413, 'JSON body too large.');
    chunks.push(chunk);
  }
  let data;
  try {
    data = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new ApiError(400, 'Invalid JSON.');
  }
  check(data && typeof data === 'object' && !Array.isArray(data), 'Expected a JSON object.');
  check(Object.keys(data).every(k => speechFields.has(k)), 'Unsupported speech parameter.');
  const { model, input, language = 'auto', seed = 42, speed = 1, response_format: format = 'mp3', stream = false } = data;
  check(['pacespeech', 'ming-3.0-tts-0.5b', 'tts-1'].includes(model), 'Use model pacespeech.');
  check(['auto', 'zh', 'en', 'de', 'es', 'fr', 'ko', 'ja'].includes(language), 'Unsupported language.');
  check(Number.isInteger(seed) && seed >= 0 && seed < 2 ** 32, 'Invalid seed.');
  check(typeof speed === 'number' && speed >= 0.25 && speed <= 4, 'Speed must be 0.25 to 4.');
  check(typeof format === 'string' && Object.hasOwn(formats, format), 'Unsupported audio format.');
  check(typeof stream === 'boolean', 'stream must be a boolean.');
  check(!stream || ['pcm', 'mp3', 'opus'].includes(format), 'Streaming requires pcm, mp3 or opus.');
  const payload = { text: bounded(input, 4096, 'input'), language, seed };
  if (data.voice != null && !['auto', 'alloy'].includes(data.voice)) {
    payload.voice = bounded(data.voice, 80, 'voice');
  }
  if (data.instructions != null) {
    check(!payload.voice, 'Choose a Ming voice or instructions.');
    payload.instruct = bounded(data.instructions, 512, 'instructions');
  }
  return { payload, format, speed, stream };
}

export async function parseTranscription(req, dir) {
  const tooLarge = new ApiError(413, 'Upload exceeds 256 MiB.');
  if (Number(req.headers['content-length']) > maxUpload + maxJSON) throw tooLarge;
  if (!/^multipart\/form-data;/i.test(req.headers['content-type'] ?? '')) {
    throw new ApiError(415, 'Expected multipart/form-data.');
  }
  let form;
  try {
    form = busboy({ headers: req.headers, limits: {
      fileSize: maxUpload + 1, files: 1, fields: 8, fieldSize: 4096, parts: 10,
    } });
  } catch {
    throw new ApiError(400, 'Invalid multipart boundary.');
  }
  const data = Object.create(null);
  const input = join(dir, 'upload');
  let writing, failure;
  function invalid() { failure ??= new ApiError(400, 'Invalid multipart fields.'); }
  form.on('filesLimit', invalid).on('partsLimit', invalid).on('fieldsLimit', invalid);
  form.on('field', (key, value, info) => {
    if (!asrFields.has(key) || key in data || info.valueTruncated) invalid();
    else data[key] = value;
  });
  form.on('file', (key, file) => {
    if (key !== 'file') {
      invalid();
      file.on('error', invalid).resume();
      return;
    }
    file.on('limit', () => { failure = tooLarge; });
    writing = pipeline(file, createWriteStream(input, { flags: 'wx', mode: 0o600 }))
      .catch(err => {
        failure ??= new ApiError(400, 'Incomplete upload.');
        form.destroy(err);
      });
  });
  // Bound the entire body, including unrecognized parts and chunked requests.
  let bytes = 0;
  const completed = new Promise((accept, reject) => {
    form.on('error', () => reject(failure || new ApiError(400, 'Invalid multipart body.')));
    form.on('close', accept);
    req.on('aborted', () => form.destroy(new Error('Upload cancelled.')));
    req.on('data', chunk => {
      bytes += chunk.length;
      if (bytes > maxUpload + maxJSON) {
        failure = tooLarge;
        req.unpipe(form);
        form.destroy(tooLarge);
      }
    });
    req.pipe(form);
  });
  try {
    await completed;
  } finally {
    await writing;
  }
  if (failure) throw failure;
  check(writing, 'A file field is required.');
  const { model, language = 'auto', response_format: format = 'json', temperature, prompt } = data;
  check(['pacetranscribe', 'cohere-transcribe-2.0', 'whisper-1'].includes(model), 'Use model pacetranscribe.');
  check(/^(auto|[a-z]{2,3})$/.test(language), 'Invalid language.');
  check(['text', 'json', 'verbose_json'].includes(format), 'Unsupported transcription format.');
  check(!prompt?.trim(), 'Cohere Transcribe does not accept a free-form prompt.');
  check(temperature === undefined || Number(temperature) === 0, 'Only greedy decoding is available.');
  return { input, language, format };
}
