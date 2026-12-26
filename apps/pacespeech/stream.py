"""Publish stable prefixes of an in-flight Ming batch, in sentence order."""

import numpy as np


def pcm16(part):
    return np.rint(np.clip(part, -1, 1) * 32767).astype("<i2")


class AudioStream:
    def __init__(self, runtime, emit):
        self.runtime = runtime
        self.emit = emit
        self.next_step = 4
        self.finished = []
        self.previous = None
        self.sent = 0

    def progress(self, step, latents, complete):
        # Geometric spacing bounds the total VAE work, even for a long sentence.
        if step < self.next_step:
            return
        self.next_step *= 2
        for i in range(len(self.finished), len(latents)):
            self._publish(self.runtime.decode(latents[i]), complete[i])
            if not complete[i]:
                break

    def finish(self, parts):
        for part in parts[len(self.finished):]:
            self._publish(part, True)
        return self.finished

    def _publish(self, part, final):
        if part.ndim != 1 or not part.size or not np.isfinite(part).all():
            raise RuntimeError("Ming returned invalid audio")
        # Ming's 4x interpolation needs the next latent for the last two
        # frames (40 ms). ISTFT also sees 30 ms of future frames. Hold one
        # 80 ms patch and use 5 ms of its stable margin to smooth BF16 drift.
        end = part.size if final else part.size - self.runtime.sample_rate * 2 // 25
        if end <= self.sent:
            if final:
                raise RuntimeError("Ming revised already streamed audio")
            return
        if self.previous is not None:
            n = min(self.runtime.sample_rate // 200, end - self.sent)
            edge = slice(self.sent, self.sent + n)
            part = part.copy()
            part[:self.sent] = self.previous[:self.sent]
            part[edge] += (self.previous[edge] - part[edge]) * np.linspace(1, 0, n, dtype=np.float32)
        pcm = pcm16(part[self.sent:end])
        if not self.sent and not pcm.any():
            if final:
                raise RuntimeError("Ming returned silent audio")
            return
        self.emit(pcm.tobytes(), self.runtime.sample_rate)
        if final:
            self.finished.append(part)
            self.previous = None
            self.sent = 0
        else:
            self.previous = part
            self.sent = end
