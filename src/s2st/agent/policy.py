"""Decision-point logic for the speech-to-speech translation agent (pure, testable).

Five explicit decision points act on each cascade stage's own output:
* **D1** input routing — audio vs text; long input -> segment + map over sentences.
* **D2** ASR-quality gate — transcript confidence below the floor -> needs_review
  (do not translate garbage); empty transcript -> fail.
* **D3** translation-verification gate — round-trip back-translation chrF vs the source
  below the floor -> flag low-confidence (skipped when no reverse translator).
* **D4** audio-QA gate — synthesized duration vs the text-expected duration out of band
  -> flag/re-synth (catches truncated or runaway synthesis).
* **D5** final-confidence gate — combine the stage confidences; below the floor ->
  needs_review.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from ..config import AgentConfig

_AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".webm")
_SENT = re.compile(r"[^.!?]*[.!?]+|\S[^.!?]*$")


def route_input(source: str, is_audio: bool, cfg: AgentConfig) -> Dict[str, Any]:
    """D1 — audio vs text; decide whether to segment a long input."""
    n = len(source or "") if not is_audio else 0
    segment = (not is_audio) and n > cfg.long_char_threshold
    branch = ("audio" if is_audio else "text") + ("_segmented" if segment else "")
    return {"is_audio": is_audio, "segment": segment, "branch": branch, "n_chars": n}


def segments(text: str) -> List[str]:
    return [s.strip() for s in _SENT.findall(text or "") if s.strip()]


def asr_quality_gate(confidence: float, transcript: str, cfg: AgentConfig) -> Dict[str, Any]:
    """D2 — is the transcript trustworthy enough to translate?"""
    if not (transcript or "").strip():
        return {"branch": "empty", "ok": False, "fail": True}
    ok = confidence >= cfg.asr_min_confidence
    return {"branch": "ok" if ok else "low_confidence", "ok": ok, "fail": False}


def verify_gate(verify_score, cfg: AgentConfig) -> Dict[str, Any]:
    """D3 — round-trip back-translation similarity gate."""
    if not cfg.verify_enabled or verify_score is None:
        return {"branch": "skipped", "ok": True}
    ok = verify_score >= cfg.verify_min_chrf
    return {"branch": "ok" if ok else "low_similarity", "ok": ok}


def audio_qa_gate(text: str, duration, cfg: AgentConfig) -> Dict[str, Any]:
    """D4 — does the synthesized audio length match the text?"""
    if duration is None:
        return {"branch": "skipped", "ok": True}
    n = max(1, len((text or "").strip()))
    spc = duration / n
    if spc < cfg.audio_min_sec_per_char:
        return {"branch": "too_short", "ok": False, "sec_per_char": round(spc, 4)}
    if spc > cfg.audio_max_sec_per_char:
        return {"branch": "too_long", "ok": False, "sec_per_char": round(spc, 4)}
    return {"branch": "ok", "ok": True, "sec_per_char": round(spc, 4)}


def final_gate(asr_conf, verify_ok: bool, audio_ok: bool, cfg: AgentConfig) -> Dict[str, Any]:
    """D5 — combine the stage signals into a final confidence + needs_review flag."""
    base = float(asr_conf if asr_conf is not None else 0.8)
    conf = base * (1.0 if verify_ok else 0.7) * (1.0 if audio_ok else 0.85)
    needs_review = conf < cfg.min_final_confidence or not verify_ok or not audio_ok
    return {"confidence": round(conf, 4), "needs_review": bool(needs_review),
            "branch": "needs_review" if needs_review else "ok"}


def looks_audio(source: str) -> bool:
    return isinstance(source, str) and source.lower().endswith(_AUDIO_EXT)


__all__ = ["route_input", "segments", "asr_quality_gate", "verify_gate", "audio_qa_gate",
           "final_gate", "looks_audio"]
