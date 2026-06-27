"""Speech-to-text front-end (pretrained Whisper) + a transcript passthrough.

``WhisperTranscriber`` wraps the HF ``automatic-speech-recognition`` pipeline
(``openai/whisper-base`` default, upgradeable to ``-large-v3``) — lazy-imported so the
package works on a box with no audio stack. ``transcribe_input`` is what the agent
calls: it routes to ASR when given audio, or **passes text straight through** when
given a transcript — so the whole cascade runs with no audio at all.

It returns an :class:`AsrResult` with the transcript, detected language, and a
confidence signal (nominal for the HF pipeline; a heuristic flags empty/degenerate
transcripts) that drives the agent's ASR-quality gate (D2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from ..config import AsrConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)

_AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".webm")


@dataclass
class AsrResult:
    text: str = ""
    language: str = ""
    confidence: float = 1.0
    source: str = "passthrough"        # whisper | passthrough | error
    segments: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "language": self.language, "confidence": round(self.confidence, 4),
                "source": self.source, "n_segments": len(self.segments), "error": self.error}


def _heuristic_quality(text: str) -> float:
    """A cheap transcript-quality proxy: penalise empty / non-lexical output."""
    t = (text or "").strip()
    if not t:
        return 0.0
    letters = sum(c.isalpha() for c in t)
    ratio = letters / max(1, len(t))
    words = len(t.split())
    base = 0.5 + 0.4 * min(1.0, words / 5.0)   # more words -> more confident
    return round(min(1.0, base * (0.5 + 0.5 * ratio)), 4)


class WhisperTranscriber:
    name = "whisper"

    def __init__(self, pipe, cfg: AsrConfig):
        self.pipe = pipe
        self.cfg = cfg

    @classmethod
    def load(cls, cfg: AsrConfig, device: Optional[int] = None) -> "WhisperTranscriber":
        from transformers import pipeline  # lazy
        dev = device if device is not None else -1
        try:
            import torch
            if torch.cuda.is_available():
                dev = 0
        except Exception:
            pass
        pipe = pipeline("automatic-speech-recognition", model=cfg.model,
                        chunk_length_s=cfg.chunk_length_s, device=dev)
        return cls(pipe, cfg)

    def transcribe(self, audio_path: str) -> AsrResult:
        gen_kwargs = {}
        if self.cfg.language:
            gen_kwargs["language"] = self.cfg.language
        try:
            out = self.pipe(audio_path, return_timestamps=self.cfg.return_timestamps,
                            generate_kwargs=gen_kwargs or None)
        except TypeError:  # older pipeline signature
            out = self.pipe(audio_path, return_timestamps=self.cfg.return_timestamps)
        text = (out.get("text") if isinstance(out, dict) else str(out)) or ""
        segs = []
        chunks = out.get("chunks") if isinstance(out, dict) else None
        if chunks:
            for c in chunks:
                ts = c.get("timestamp") or (None, None)
                segs.append({"text": (c.get("text") or "").strip(), "start": ts[0], "end": ts[1]})
        conf = max(0.6, _heuristic_quality(text))   # real audio that decoded gets a floor
        return AsrResult(text=text.strip(), language=self.cfg.language, confidence=conf,
                         source="whisper", segments=segs)


def transcribe_input(source: Union[str, dict], cfg: AsrConfig, *, is_audio: Optional[bool] = None) -> AsrResult:
    """Route audio->Whisper or text->passthrough. Never raises: on ASR failure or
    missing audio libs with an audio input, returns an error-flagged AsrResult so the
    agent can surface a clear failure (D2)."""
    if isinstance(source, dict):
        source = source.get("audio") or source.get("text") or source.get("transcript") or ""
    looks_audio = is_audio if is_audio is not None else (
        isinstance(source, str) and source.lower().endswith(_AUDIO_EXT))
    if looks_audio and cfg.enabled:
        try:
            return WhisperTranscriber.load(cfg).transcribe(source)
        except Exception as exc:
            logger.warning("ASR unavailable (%s); returning error result.", exc)
            return AsrResult(text="", language=cfg.language, confidence=0.0,
                             source="error", error=str(exc))
    # transcript passthrough (text given directly)
    text = str(source).strip()
    return AsrResult(text=text, language=cfg.language,
                     confidence=_heuristic_quality(text), source="passthrough")


__all__ = ["AsrResult", "WhisperTranscriber", "transcribe_input"]
