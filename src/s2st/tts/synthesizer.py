"""Text-to-speech back-end behind a uniform interface (target translation -> audio).

``BaseTTS.synthesize(text) -> TTSResult`` chunks long text, synthesizes each chunk and
concatenates. Backends, in fallback order:

* ``SpeechT5TTS``   – PRIMARY for English output: microsoft/speecht5_tts +
  speecht5_hifigan + a cmu-arctic x-vector (all MIT).
* ``PlaceholderTTS`` – ultimate floor: deterministic low-amplitude audio sized to the
  text, so the cascade (and tests/CI) always produce a valid waveform with no model.

All heavy imports are lazy; ``load_tts_backend`` never raises. ``save_wav`` writes a
mono 16-bit WAV with the stdlib (no soundfile needed).
"""

from __future__ import annotations

import hashlib
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..config import TtsConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)

_SEC_PER_CHAR = 0.06


@dataclass
class TTSResult:
    audio: np.ndarray          # float32 mono in [-1, 1]
    sample_rate: int
    backend: str

    @property
    def duration(self) -> float:
        return len(self.audio) / float(self.sample_rate) if self.sample_rate else 0.0


def _chunk_text(text: str, max_chars: int) -> List[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sents = re.findall(r"[^.!?]*[.!?]+|\S[^.!?]*$", text)
    chunks, cur = [], ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= max_chars:
            cur += " " + s
        else:
            chunks.append(cur); cur = s
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


class BaseTTS:
    name = "base"

    def __init__(self, cfg: TtsConfig, sample_rate: int, max_chars: int):
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.max_chars = max_chars

    def _synth_one(self, text: str) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def synthesize(self, text: str) -> TTSResult:
        chunks = _chunk_text(text, self.max_chars)
        if not chunks:
            return TTSResult(np.zeros(0, dtype=np.float32), self.sample_rate, self.name)
        gap = np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)
        pieces: List[np.ndarray] = []
        for i, c in enumerate(chunks):
            try:
                wav = self._synth_one(c).astype(np.float32)
            except Exception as exc:
                logger.warning("%s failed on a chunk (%s); inserting silence", self.name, exc)
                wav = np.zeros(int(len(c) * _SEC_PER_CHAR * self.sample_rate), dtype=np.float32)
            pieces.append(wav)
            if i < len(chunks) - 1:
                pieces.append(gap)
        audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        return TTSResult(audio, self.sample_rate, self.name)


class PlaceholderTTS(BaseTTS):
    name = "placeholder"

    def __init__(self, cfg: TtsConfig):
        super().__init__(cfg, sample_rate=cfg.sample_rate, max_chars=cfg.max_chars_per_chunk)

    def _synth_one(self, text: str) -> np.ndarray:
        n = max(int(len(text) * _SEC_PER_CHAR * self.sample_rate), int(0.3 * self.sample_rate))
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2 ** 32)
        rng = np.random.default_rng(seed)
        env = np.linspace(0.6, 1.0, n)
        return (rng.standard_normal(n) * 0.02 * env).astype(np.float32)


class SpeechT5TTS(BaseTTS):
    name = "speecht5"

    def __init__(self, cfg: TtsConfig, device: Optional[str] = None):
        super().__init__(cfg, sample_rate=16000, max_chars=min(cfg.max_chars_per_chunk, 480))
        import torch  # lazy
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SpeechT5Processor.from_pretrained(cfg.speecht5_processor)
        self.model = SpeechT5ForTextToSpeech.from_pretrained(cfg.speecht5_model).to(self.device).eval()
        self.vocoder = SpeechT5HifiGan.from_pretrained(cfg.speecht5_vocoder).to(self.device).eval()
        self.speaker = self._load_speaker()

    def _load_speaker(self):
        import torch
        try:
            from datasets import load_dataset
            ds = load_dataset(self.cfg.xvectors, split="validation")
            return torch.tensor(ds[7306]["xvector"]).unsqueeze(0).to(self.device)
        except Exception as exc:
            logger.info("x-vector load failed (%s); using a zero speaker embedding", exc)
            return torch.zeros(1, 512).to(self.device)

    def _synth_one(self, text: str) -> np.ndarray:
        torch = self._torch
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            speech = self.model.generate_speech(inputs["input_ids"], self.speaker, vocoder=self.vocoder)
        return speech.detach().cpu().numpy().astype(np.float32)


_BACKENDS = {"speecht5": SpeechT5TTS}


def load_tts_backend(cfg: TtsConfig, backend: Optional[str] = None,
                     device: Optional[str] = None) -> BaseTTS:
    """Return a working TTS backend, falling back to the placeholder."""
    requested = backend or cfg.backend
    if requested == "placeholder":
        return PlaceholderTTS(cfg)
    order = [b for b in ([requested] if requested and requested != "auto" else []) if b in _BACKENDS]
    if "speecht5" not in order:
        order.append("speecht5")
    for name in order:
        try:
            inst = _BACKENDS[name](cfg, device=device)
            logger.info("TTS backend: %s (%d Hz)", inst.name, inst.sample_rate)
            return inst
        except Exception as exc:
            logger.info("TTS backend %s unavailable (%s); trying next", name, exc)
    logger.info("Falling back to placeholder TTS (no model).")
    return PlaceholderTTS(cfg)


def save_wav(result: TTSResult, path: str | Path) -> str:
    """Write a mono 16-bit PCM WAV with the stdlib (no soundfile dependency)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    audio = np.clip(np.asarray(result.audio, dtype=np.float32), -1.0, 1.0)
    pcm = (audio * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(result.sample_rate or 16000)
        w.writeframes(pcm.tobytes())
    return str(p)


__all__ = ["TTSResult", "BaseTTS", "PlaceholderTTS", "SpeechT5TTS", "load_tts_backend", "save_wav"]
