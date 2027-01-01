"""Black-box PaceAPI tests. Build paceapi first. Only inference workers are fake."""

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time
import unittest
import wave


ROOT = Path(__file__).resolve().parents[1]
SPEECH = "/v1/audio/speech"
ASR = "/v1/audio/transcriptions"
TEXT = "早上好。"
FORM = "multipart/form-data; boundary=pace-test"


def wav(seconds=1, rate=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes(bytes(seconds * rate * 2))
    return data.getvalue()


def multipart(audio, **fields):
    body = b'--pace-test\r\nContent-Disposition: form-data; name="file"; filename="../../escape.wav"\r\n'
    body += b"Content-Type: application/octet-stream\r\n\r\n" + audio + b"\r\n"
    for key, value in fields.items():
        body += f'--pace-test\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
    return body + b"--pace-test--\r\n"


class PaceAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "build/paceapi").is_file():
            raise FileNotFoundError("Run cmake --build build --target paceapi first.")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.key = self.root / "config/api.key"
        for name in ("models/cohere-transcribe-2-q8_0.gguf", "models/ming-3.0-tts-0.5b/q8/model.safetensors",
                     "ane/encoder-m3500.mlmodelc", "ane/encoder-m3500.json",
                     "apps/paceapi/index.html"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for name in ("build/pacespeech", "build/pacetranscribe"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "tests/paceapi_fixtures/worker.py", self.root / name)
            (self.root / name).chmod(0o700)
        shutil.copy(ROOT / "apps/paceapi/index.html", self.root / "apps/paceapi")
        shutil.copy(ROOT / "build/paceapi", self.root / "build")
        self.args = ["--key-file", str(self.key)]
        self.env = dict(os.environ, TMPDIR=str(self.root), HOME=str(self.root),
                        PACE_TEST_READER=str(ROOT / "build/pacetranscribe"))

    def start(self, *args):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        proc = subprocess.Popen(["build/paceapi", *args, *self.args, "--port", str(self.port)],
                                cwd=self.root, env=self.env, start_new_session=True)

        def stop():
            (self.root / "release").touch()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()

        self.addCleanup(stop)
        self.server = proc
        for _ in range(250):
            self.assertIsNone(proc.poll(), "PaceAPI exited during startup")
            try:
                health = self.health()
                self.token = "Bearer " + self.key.read_text().strip()
                self.assertEqual(health, dict(status="ok", busy=False, speech_loaded=True, transcription_loaded=True))
                return
            except ConnectionRefusedError:
                time.sleep(0.02)
        self.fail("PaceAPI startup timed out")

    def test_translation(self):
        shutil.copy(ROOT / "build/pacetranslate", self.root / "build")
        models = self.root / "empty"
        self.start("--translate-models-dir", str(models))
        path = "/v1/translate"
        self.request(path + "/status", auth="", status=401)
        self.request(path, b"{}", auth="", status=401)
        self.request(path, status=405)
        self.request(path, b"{}", content="text/plain", status=415)
        state = json.loads(self.request(path + "/status")[1])
        self.assertFalse(state["ready"])
        self.assertEqual(state["models_dir"], str(models))
        self.assertEqual(state["pace"], "balanced")
        self.assertIn(state["backend"], ("cpu", "metal"))
        base = dict(src="en", tgt="zh", text="Hello")
        for changes in [dict(beam=True), dict(beam=3), dict(ctrl_mask=-1), dict(is_html=1),
                        dict(texts=["one"]), dict(src="../en"), dict(pace="fast"), dict(id=123)]:
            self.request(path, json.dumps(base | changes), status=400)
        self.request(path, json.dumps(base), status=503)

    @unittest.skipUnless(os.environ.get("TINYTRANSLATE_MODELS_DIR"), "No local translation packs")
    def test_translation_real(self):
        shutil.copy(ROOT / "build/pacetranslate", self.root / "build")
        self.start()
        path = "/v1/translate"
        state = json.loads(self.request(path + "/status")[1])
        self.assertTrue(state["ready"])
        self.assertIn("en", state["sources"])
        self.assertIn("zh", state["targets"])
        payload = dict(src="en", tgt="zh", text="Hello, world!", pace="max")
        headers, data = self.request(path, json.dumps(payload))
        self.assertIn("Server-Timing", headers)
        self.assertEqual(json.loads(data)["translation"], "你好，世界！")
        batch = dict(src="en", tgt="zh", texts=["Cancel", "", "<code>user_id</code>", "Cancel"],
                     beam=2, ctrl_mask=4, is_html=True)
        reply = json.loads(self.request(path, json.dumps(batch))[1])
        self.assertEqual(reply["pace"], "balanced")
        self.assertEqual(reply["translations"], ["取消", "", "<code>user_id</code>", "取消"])

    def jobs(self):
        path = self.root / "jobs.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def request(self, path, body=None, content="application/json", *, auth=None, status=200, live=False):
        headers = {"Content-Type": content, "Connection": "close"}
        if auth is None:
            auth = self.token
        if auth:
            headers["Authorization"] = auth
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            if status is None:
                return response.status, response.headers, response.read()
            self.assertEqual(response.status, status, path)
            h = response.headers
            self.assertEqual(h["Cache-Control"], "no-store")
            self.assertEqual(h["X-Content-Type-Options"], "nosniff")
            if live:
                return response
            data = response.read()
            if status >= 400:
                error = json.loads(data)["error"]
                self.assertEqual(error["code"], status)
                kind = {401: "authentication_error", 429: "rate_limit_error"}.get(status)
                self.assertEqual(error["type"], kind or ("server_error" if status >= 500 else "invalid_request_error"))
                self.assertNotIn(b"private", data)
            return h, data

    def health(self):
        return json.loads(self.request("/health", auth="")[1])

    def say(self, status=200, live=False, **changes):
        payload = dict(model="pacespeech", input=TEXT, voice="灵小柔", response_format="wav")
        return self.request(SPEECH, json.dumps(payload | changes, ensure_ascii=False).encode(),
                            status=status, live=live)

    def hear(self, audio, fmt="json", status=200, **changes):
        fields = dict(model="pacetranscribe", language="zh", response_format=fmt)
        return self.request(ASR, multipart(audio, **(fields | changes)), FORM, status=status)

    def test_private_key_and_cli(self):
        def check(*args):
            return subprocess.run(["build/paceapi", "--check", *self.args, *args], cwd=self.root,
                                  env=self.env, capture_output=True, timeout=5)
        self.assertEqual(check().returncode, 0)
        key = self.key.read_bytes()
        self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        self.assertGreaterEqual(len(key.strip()), 32)
        self.assertEqual(check().returncode, 0)
        self.assertEqual(self.key.read_bytes(), key)
        for flag, value in [("--host", "0.0.0.0"), ("--port", "0"), ("--pace", "fast"),
                            ("--batch-size", "3"), ("--speech-precision", "q3")]:
            self.assertNotEqual(check(flag, value).returncode, 0)
        invalid = self.root / "invalid-checkpoint"
        invalid.touch()
        self.assertNotEqual(check().returncode, 0)
        invalid.unlink()
        page = self.root / "apps/paceapi/index.html"
        page.rename(page.with_suffix(".bak"))
        self.assertNotEqual(check().returncode, 0)
        page.with_suffix(".bak").rename(page)
        self.key.chmod(0o644)
        rejected = check()
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn(b"private", rejected.stderr)
        self.assertEqual(self.jobs(), [])

    def test_web_and_auth(self):
        self.start()
        h, page = self.request("/?test", auth="")
        self.assertEqual(page, (ROOT / "apps/paceapi/index.html").read_bytes())
        self.assertIn("text/html", h["Content-Type"])
        for directive in ("default-src 'none'", "connect-src 'self'", "frame-ancestors 'none'"):
            self.assertIn(directive, h["Content-Security-Policy"])
        self.request(SPEECH, b"{}", auth="", status=401)
        h, _ = self.request("/v1/models", auth="Bearer wrong", status=401)
        self.assertEqual(h["WWW-Authenticate"], "Bearer")
        models = json.loads(self.request("/v1/models")[1])
        self.assertEqual(models["object"], "list")
        self.assertEqual([row["id"] for row in models["data"]], ["pacespeech", "pacetranscribe"])
        self.request("/v1/missing", status=404)
        self.request(SPEECH, status=405)

    def test_invalid_requests_do_not_reach_workers(self):
        self.start()
        for change in [dict(model="../../bad"), dict(speed=-1), dict(speed=True), dict(instructions="soft"),
                       dict(input=" "), dict(output_dir="/tmp"), dict(seed=True), dict(seed=2**32),
                       dict(stream="true"), dict(stream=1), dict(stream=True), dict(response_format="constructor")]:
            with self.subTest(change=change):
                self.say(status=400, **change)
        self.say(input="a" * 70000, status=413)
        self.request(SPEECH, b"{", status=400)
        self.request(SPEECH, b"{}", "text/plain", status=415)
        self.request(ASR, b"{}", status=415)
        self.request(ASR, multipart(wav())[:-20], FORM, status=400)
        for change in [dict(prompt="unsupported"), dict(temperature=1), dict(language="zh-CN"), dict(foo=1)]:
            self.hear(wav(), status=400, **change)
        for data in (b"bad audio", wav(0), wav()[:155]):
            self.hear(data, status=400)
        self.assertEqual(self.jobs(), [])

    def test_chunked_upload_and_json(self):
        self.start()
        form = multipart(wav(), model="cohere-transcribe-2.0", temperature="0")
        # Split both MIME boundaries and form headers across HTTP chunks.
        chunks = iter([form[:3], form[3:55], form[55:-7], form[-7:]])
        _, result = self.request(ASR, chunks, 'multipart/form-data; boundary="pace-test"')
        self.assertEqual(json.loads(result), dict(text=TEXT))
        body = json.dumps(dict(model="pacespeech", input=TEXT), ensure_ascii=False).encode()
        h, _ = self.request(SPEECH, iter([body[:-4], body[-4:]]))
        self.assertEqual(h["Content-Type"], "audio/mpeg")
        self.assertEqual(self.jobs()[-1]["text"], TEXT)

    def test_audio_roundtrip_and_isolation(self):
        self.start()
        for fmt, mime, magic in [("wav", "wav", b"RIFF"), ("mp3", "mpeg", b"ID3"), ("opus", "ogg", b"OggS"),
                                 ("flac", "flac", b"fLaC"), ("aac", "aac", b"\xff"), ("pcm", "pcm", b"")]:
            with self.subTest(fmt=fmt):
                h, audio = self.say(response_format=fmt, seed=0)
                self.assertEqual(h["Content-Type"], "audio/" + mime)
                self.assertEqual(int(h["Content-Length"]), len(audio))
                self.assertEqual(h["X-SiliconPace-Model"], "pacespeech")
                self.assertEqual(h["X-Audio-Seconds"], "1.000")
                self.assertIn("infer;dur=", h["Server-Timing"])
                self.assertTrue(audio.startswith(magic))
                if fmt == "pcm":
                    self.assertEqual(len(audio), 48000)
                    continue
                if fmt == "aac":
                    continue  # ADTS has encoder delay.
                for response in ("text", "json", "verbose_json"):
                    h, data = self.hear(audio, response)
                    self.assertEqual(h["X-Audio-Seconds"], "1.000")
                    self.assertEqual(h["X-SiliconPace-Model"], "pacetranscribe")
                    self.assertEqual(h["X-SiliconPace-Decoder-Slots"], "2")
                    self.assertEqual(h["X-SiliconPace-ANE-Chunks"], "0")
                    for stage in ("queue", "infer", "upload", "decode_audio", "startup", "wait", "ane_load", "ane"):
                        self.assertIn(stage + ";dur=", h["Server-Timing"])
                    if response == "text":
                        self.assertEqual(data.decode(), TEXT)
                    elif response == "json":
                        self.assertEqual(json.loads(data), dict(text=TEXT))
                    else:
                        segment = dict(id=0, start=0, end=1, text=TEXT)
                        self.assertEqual(json.loads(data), dict(task="transcribe", language="zh", text=TEXT,
                                                                duration=1, segments=[segment]))
        jobs = self.jobs()
        self.assertEqual(jobs[0]["seed"], 0)
        dirs = [Path(job["output_dir"]).parent for job in jobs]
        self.assertEqual(len(set(dirs)), len(dirs))
        self.assertFalse(any(path.exists() for path in dirs[:-1]))

    def test_pcm_fast_path_and_scheduling(self):
        self.start("--ane-model-dir", str(self.root / "ane"))
        raw = wav()
        tagged = bytearray(raw[:36] + b"LIST\x04\0\0\0INFO" + raw[36:])
        struct.pack_into("<I", tagged, 4, len(tagged) - 8)
        for data in (raw, tagged):
            self.hear(data, model="whisper-1")
            job = self.jobs()[-1]
            self.assertEqual(Path(job["input"]).name, "upload")
            self.assertEqual((job["ane"], job["enc_batch"], job["dec_batch"]), (False, 1, 2))
        h, _ = self.hear(wav(120))
        job = self.jobs()[-1]
        self.assertEqual((job["ane"], job["enc_batch"], job["dec_batch"]), (True, 3, 4))
        self.assertEqual(h["X-SiliconPace-ANE-Reused"], "1")
        self.assertEqual(h["X-SiliconPace-ANE-Chunks"], "2")

        self.hear(wav(1000, rate=1000))
        job = self.jobs()[-1]
        self.assertEqual((job["ane"], job["enc_batch"], job["dec_batch"]), (True, 4, 32))

    def test_long_audio_without_ane(self):
        self.start()
        self.hear(wav(1000, rate=1000))
        job = self.jobs()[-1]
        self.assertEqual((job["ane"], job["enc_batch"], job["dec_batch"]), (False, 8, 24))

    def test_container_probe_and_local_only(self):
        self.start()
        # Upload metadata intentionally says "escape.wav". Decode the media
        # from bytes and select its first audio track, even behind video.
        def riff(tag, body):
            return tag + struct.pack("<I", len(body)) + body + b"\0" * (len(body) % 2)

        pcm = wav()
        audio = riff(b"LIST", b"strl" + riff(b"strh", b"auds" + bytes(52)) + riff(b"strf", pcm[20:36]))
        other = riff(b"LIST", b"strl" + riff(b"strh", b"vids" + bytes(52)))
        tracks = riff(b"LIST", b"hdrl" + other + audio)
        media = riff(b"LIST", b"movi" + riff(b"00dc", b"video") + riff(b"01wb", pcm[44:]))
        avi = riff(b"RIFF", b"AVI " + tracks + media)
        headers, _ = self.hear(avi)
        self.assertEqual(headers["X-Audio-Seconds"], "1.000")
        self.assertEqual(Path(self.jobs()[-1]["input"]).name, "input.wav")
        (self.root / "local.wav").write_bytes(pcm)
        url = (self.root / "local.wav").as_uri()
        for bad in (avi[:-15], b"\x1a\x45\xdf\xa3" + bytes(56), b"\x30\x26\xb2\x75" + bytes(80),
                    f"#EXTM3U\n#EXTINF:1,\n{url}\n#EXT-X-ENDLIST\n".encode(),
                    f"ffconcat version 1.0\nfile '{url}'\n".encode()):
            with self.subTest(prefix=bad[:12]):
                self.hear(bad, status=400)
        self.assertEqual(len(self.jobs()), 1)

    def test_webm_partial_last_opus_block(self):
        self.start()

        def element(tag, data):
            return bytes.fromhex(tag) + struct.pack(">H", 0x4000 + len(data)) + data

        # Two 20 ms Opus silence packets. Only 7 ms of the last one belong
        # to the recording. The upload has no usable extension or MIME hint.
        header = element("1a45dfa3", element("4282", b"webm") + element("4287", b"\x04") + element("4285", b"\x02"))
        info = element("1549a966", element("2ad7b1", b"\x0f\x42\x40") +
                       element("4d80", b"test") + element("5741", b"test"))
        opus = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, 0, 48000, 0, 0)
        audio = element("e1", element("b5", struct.pack(">d", 48000)) + element("9f", b"\x01"))
        track = (element("d7", b"\x01") + element("73c5", b"\x01") + element("83", b"\x02") +
                 element("86", b"A_OPUS") + element("63a2", opus) + audio)
        tracks = element("1654ae6b", element("ae", track))
        silence = b"\xf8\xff\xfe"
        first = element("a3", b"\x81\x00\x00\x80" + silence)
        last = element("a0", element("a1", b"\x81\x00\x14\x00" + silence) + element("9b", b"\x07"))
        cluster = element("1f43b675", element("e7", b"\x00") + first + last)
        headers, _ = self.hear(header + element("18538067", info + tracks + cluster))
        self.assertEqual(headers["X-Audio-Seconds"], "0.027")

    def test_stream_granules_and_short_flac(self):
        self.start()
        # 96,877 frames at half speed land within one resampled sample of
        # an Opus page boundary. A 441-frame clip is below a default FLAC block.
        for fmt, frames, speed, stream in [
            ("flac", 441, 1, False), ("opus", 96877, 0.5, True),
            ("opus", 96877, 0.5, False), ("pcm", 44100, 4, True),
            ("wav", 44100, 0.25, False), ("pcm", 454, 0.25, True)
        ]:
            with self.subTest(fmt=fmt, frames=frames, speed=speed, stream=stream):
                _, body = self.say(input=f"frames={frames}", response_format=fmt, speed=speed, stream=stream)
                seconds = frames / 44100 / speed
                if fmt == "pcm":
                    self.assertAlmostEqual(len(body) / 48000, seconds, delta=1 / 24000)
                    self.assertGreater(max(memoryview(body).cast("h")), 1000)
                else:
                    h, _ = self.hear(body)
                    self.assertAlmostEqual(float(h["X-Audio-Seconds"]), seconds, delta=0.001)
                    if fmt == "opus":
                        self.assertEqual(body.count(b"OpusHead"), 1)
                        self.assertTrue(body[body.rindex(b"OggS") + 5] & 4)

    def test_live_pcm_and_overload(self):
        self.start()
        with self.say(input="hold", stream=True, response_format="pcm", live=True) as stream:
            self.assertEqual(stream.headers["Content-Type"], "audio/pcm")
            self.assertIsNone(stream.headers["Content-Length"])
            self.assertIn("first_audio;dur=", stream.headers["Server-Timing"])
            first = stream.read(1024)
            self.assertEqual(len(first), 1024)
            self.assertTrue(self.health()["busy"])
            # The active stream holds one of four slots. Three queue, one is rejected.
            with ThreadPoolExecutor(4) as pool:
                requests = [pool.submit(self.say, status=None) for _ in range(4)]
                try:
                    done, pending = wait(requests, timeout=3, return_when=FIRST_COMPLETED)
                    self.assertEqual(len(done), 1)
                    status, h, data = done.pop().result()
                    self.assertEqual(status, 429)
                    self.assertEqual(h["Retry-After"], "2")
                    self.assertEqual(json.loads(data)["error"]["type"], "rate_limit_error")
                    self.assertEqual(len(self.jobs()), 1)
                finally:
                    (self.root / "release").touch()
                pcm = first + stream.read()
                self.assertEqual([job.result()[0] for job in pending], [200] * 3)
            self.assertEqual(len(pcm), 48000)
            self.assertGreater(struct.unpack_from("<h", pcm, 12000)[0], 7900)
            self.assertLess(struct.unpack_from("<h", pcm, 36000)[0], -7900)

    def test_encoded_streams_and_worker_errors(self):
        self.start()
        for fmt in ("mp3", "opus"):
            _, audio = self.say(stream=True, speed=1.25, response_format=fmt)
            h, _ = self.hear(audio)
            self.assertAlmostEqual(float(h["X-Audio-Seconds"]), 0.8, delta=0.08)
        self.say(input="fail", stream=True, response_format="pcm", status=500)
        self.say(input="fail", status=500)
        self.say(voice="unknown", status=400)
        self.hear(wav(), language="xx", status=400)
        h, _ = self.say(model="tts-1", voice="alloy", instructions=" soft ", speed=2)
        self.assertEqual(h["X-Source-Audio-Seconds"], "1.000")
        self.assertEqual(self.jobs()[-1]["instruct"], "soft")

    def test_disconnect_restarts_worker(self):
        self.start()
        with self.say(input="hold", stream=True, response_format="pcm", live=True) as stream:
            self.assertTrue(stream.read(512))
        _, pcm = self.say(stream=True, response_format="pcm")
        self.assertEqual(len(pcm), 48000)
        self.assertNotEqual(self.jobs()[0]["pid"], self.jobs()[1]["pid"])

    def test_shutdown_finishes_admitted_stream(self):
        self.start()
        with self.say(input="hold", stream=True, response_format="pcm", live=True) as stream:
            first = stream.read(512)
            self.server.terminate()
            for _ in range(100):
                try:
                    with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                        pass
                except ConnectionRefusedError:
                    break
                time.sleep(0.01)
            else:
                self.fail("Signal did not close the listener")
            self.assertIsNone(self.server.poll())
            (self.root / "release").touch()
            self.assertEqual(len(first + stream.read()), 48000)
        self.assertEqual(self.server.wait(timeout=3), 0)

    def test_unread_transcript_releases_admission(self):
        self.start("--timeout-ms", "1000")
        (self.root / "large-reply").touch()
        data = multipart(wav(), model="pacetranscribe", response_format="text", language="zh")
        # A receiver that stops after the first bytes must not pin the upload.
        with socket.socket() as peer:
            peer.settimeout(4)
            peer.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            peer.connect(("127.0.0.1", self.port))
            headers = (f"POST {ASR} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                       f"Authorization: {self.token}\r\nContent-Type: {FORM}\r\nContent-Length: {len(data)}\r\n\r\n")
            peer.sendall(headers.encode() + data)
            self.assertIn(b"200 OK", peer.recv(100))
            upload = Path(self.jobs()[0]["output_dir"]).parent
            self.assertEqual(self.health()["status"], "ok")
            end = time.monotonic() + 3
            while upload.exists() and time.monotonic() < end:
                time.sleep(0.05)
            self.assertFalse(upload.exists())

    def test_keep_alive_request_isolation(self):
        self.start()
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            for body, code in [(b'{', 400), (b'{"model":"pacespeech","input":"next","response_format":"wav"}', 200)]:
                conn.request("POST", "/v1/audio/speech", body,
                             {"Content-Type": "application/json", "Authorization": self.token})
                reply = conn.getresponse()
                self.assertEqual(reply.status, code)
                self.assertFalse(reply.will_close)
                data = reply.read()
                self.assertTrue(data.startswith(b"RIFF") if code == 200 else json.loads(data)["error"])
            self.assertEqual(len(self.jobs()), 1)

    def test_stream_end_releases_keep_alive_connection(self):
        self.start()
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            for fmt in ("pcm", "opus", "mp3") * 3:
                payload = json.dumps(dict(model="pacespeech", input=TEXT, stream=True, response_format=fmt))
                conn.request("POST", SPEECH, payload.encode(),
                             {"Content-Type": "application/json", "Authorization": self.token})
                reply = conn.getresponse()
                self.assertEqual(reply.status, 200)
                self.assertTrue(reply.chunked and not reply.will_close)
                data = reply.read()
                self.assertGreater(len(data), 100)
                if fmt == "pcm":
                    self.assertEqual(len(data), 48000)
                # The next request must see the completed encoder and a free lane.
                conn.request("GET", "/health")
                self.assertFalse(json.loads(conn.getresponse().read())["busy"])
        self.assertEqual(len({row["pid"] for row in self.jobs()}), 1)

    def test_timeout_restarts_worker(self):
        self.start("--timeout-ms", "500")
        self.say(input="timeout", status=504)
        _, audio = self.say()
        self.assertTrue(audio.startswith(b"RIFF"))
        self.assertNotEqual(self.jobs()[0]["pid"], self.jobs()[1]["pid"])


if __name__ == "__main__":
    unittest.main()
