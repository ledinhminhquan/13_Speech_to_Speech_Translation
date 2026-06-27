"""The speech-to-speech translation agent — a deterministic FSM over the cascade.

    route (D1) -> transcribe (ASR, D2 quality gate) -> translate (MT)
        -> verify (D3 round-trip gate) -> synthesize (TTS, D4 audio-QA gate)
        -> finalize (D5 confidence gate)

Holds the MT translator (+ an optional reverse translator for D3), and lazily the TTS
backend (loaded once). Runs fully offline (text passthrough ASR + dictionary MT +
placeholder TTS) and upgrades to Whisper + a fine-tuned/pretrained seq2seq + SpeechT5
when present. Every step is timed and traced; the system flags low-confidence output
for human review (needs_review) rather than presenting it as final. Same input + same
models + brain disabled => identical output.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from ..config import AppConfig, audio_dir, ensure_dirs
from ..logging_utils import JsonlLogger, get_logger, utc_stamp
from . import tools
from .llm_orchestrator import LLMBrain
from .state import JobState, JobStatus, ToolTrace

logger = get_logger(__name__)


class S2STAgent:
    def __init__(self, cfg: Optional[AppConfig] = None, *, load_model: bool = True,
                 translator=None, back_translator=None, tts=None):
        self.cfg = cfg or AppConfig()
        if translator is None:
            from ..mt.translator import load_translator
            translator = load_translator(self.cfg.mt, prefer="transformer" if load_model else "dictionary")
        self.translator = translator
        # reverse translator for D3 (only when a many-to-many model is loaded)
        self.back_translator = back_translator
        if self.back_translator is None and load_model and getattr(translator, "name", "") == "transformer":
            try:
                from ..config import MtConfig
                from ..mt.translator import TransformerTranslator
                rev_cfg = MtConfig(**{**self.cfg.mt.__dict__})
                rev_cfg.src_lang, rev_cfg.tgt_lang = self.cfg.mt.tgt_lang, self.cfg.mt.src_lang
                self.back_translator = TransformerTranslator(translator.model, translator.tok, rev_cfg,
                                                             version=translator.version)
            except Exception as exc:
                logger.info("reverse translator unavailable (%s); D3 verify will skip", exc)
        self._tts = tts
        self._tts_loaded = tts is not None
        self.brain = LLMBrain(self.cfg.agent)
        ensure_dirs()
        self._log = JsonlLogger(self.cfg.serving.request_log_path) if self.cfg.serving.log_requests else None

    def _tts_backend(self):
        if not self._tts_loaded:
            from ..tts.synthesizer import load_tts_backend
            self._tts = load_tts_backend(self.cfg.tts)
            self._tts_loaded = True
        return self._tts

    def _step(self, job: JobState, name: str, fn: Callable[[], JobState], summary: str = "") -> JobState:
        t0 = time.perf_counter()
        try:
            job = fn()
            ok, err = True, None
        except Exception as exc:
            logger.warning("tool %s failed: %s", name, exc)
            ok, err = False, str(exc)
        job.add_trace(ToolTrace(tool=name, ok=ok, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                                summary=summary or name, error=err))
        return job

    def run(self, source: str, *, is_audio: Optional[bool] = None, synth: bool = True,
            save: bool = True) -> JobState:
        job = JobState(source=source, is_audio=is_audio, synth=synth,
                       src_lang=self.cfg.mt.src_lang, tgt_lang=self.cfg.mt.tgt_lang)
        if not (source or "").strip():
            job.status = JobStatus.FAILED
            return job
        t0 = time.perf_counter()
        job = self._step(job, "route", lambda: tools.tool_route(job, self.cfg), summary="input routing (D1)")
        job = self._step(job, "transcribe", lambda: tools.tool_transcribe(job, self.cfg),
                         summary="ASR + quality gate (D2)")
        job = self._step(job, "translate", lambda: tools.tool_translate(job, self.cfg, translator=self.translator),
                         summary="machine translation")
        job = self._step(job, "verify", lambda: tools.tool_verify(job, self.cfg, back_translator=self.back_translator),
                         summary="round-trip verify (D3)")
        out_path = str(audio_dir() / f"s2st-{utc_stamp()}.wav") if (synth and save) else None
        job = self._step(job, "synthesize", lambda: tools.tool_synthesize(job, self.cfg, tts=self._tts_backend(),
                                                                          out_path=out_path),
                         summary="TTS + audio-QA gate (D4)")
        job = self._step(job, "finalize", lambda: tools.tool_finalize(job, self.cfg), summary="final gate (D5)")

        # optional advisory brain (does not change the translation)
        if self.brain.available() and job.translation:
            note = self.brain.quality_note(job.transcript, job.translation, job.src_lang, job.tgt_lang)
            if note:
                job.metrics["brain_note"] = note
                job.metrics["brain_used"] = True
        job.metrics["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if save and self._log is not None:
            try:
                self._log.log("translation", src_lang=job.src_lang, tgt_lang=job.tgt_lang,
                              status=job.status.value, needs_review=job.needs_review,
                              asr_source=job.asr_source, metrics=job.metrics)
            except Exception:
                pass
        return job

    def translate_text(self, text: str) -> dict:
        """Fast text-only path (no synthesis)."""
        job = self.run(text, is_audio=False, synth=False, save=False)
        return {"translation": job.translation, "transcript": job.transcript,
                "confidence": job.confidence, "needs_review": job.needs_review,
                "model_version": job.model_versions.get("mt", "?")}


_AGENT: Optional[S2STAgent] = None


def get_agent(cfg: Optional[AppConfig] = None, **kwargs) -> S2STAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = S2STAgent(cfg, **kwargs)
    return _AGENT


__all__ = ["S2STAgent", "get_agent"]
