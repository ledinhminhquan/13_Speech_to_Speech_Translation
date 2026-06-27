"""Agent tools — each operates on the JobState and returns it.

Tools wrap the cascade stages (ASR / MT / verify / TTS) + the D1-D5 policy. They run
against the offline stack (text passthrough ASR + dictionary MT + placeholder TTS) so
the whole pipeline runs offline for tests/CI. The orchestrator wraps each call with
timing/trace; tools never raise past it.
"""

from __future__ import annotations

from typing import Any, List, Optional

from ..config import AppConfig
from ..logging_utils import get_logger
from ..training.metrics import chrf
from . import policy
from .state import Decision, JobState, JobStatus

logger = get_logger(__name__)


def tool_route(job: JobState, cfg: AppConfig) -> JobState:
    """D1 — input routing (audio vs text; segment long inputs)."""
    if job.is_audio is None:
        job.is_audio = policy.looks_audio(job.source)
    route = policy.route_input(job.source, job.is_audio, cfg.agent)
    job.segmented = route["segment"]
    job.add_decision(Decision("D1", "input_routing", route["branch"],
                              detail=f"is_audio={job.is_audio}, n_chars={route['n_chars']}"))
    return job


def tool_transcribe(job: JobState, cfg: AppConfig) -> JobState:
    """ASR (or passthrough) + D2 quality gate."""
    from ..asr.transcriber import transcribe_input
    res = transcribe_input(job.source, cfg.asr, is_audio=job.is_audio)
    job.transcript = res.text
    job.asr_confidence = res.confidence
    job.asr_source = res.source
    job.model_versions["asr"] = "whisper:" + cfg.asr.model if res.source == "whisper" else "passthrough"
    gate = policy.asr_quality_gate(res.confidence, res.text, cfg.agent)
    job.add_decision(Decision("D2", "asr_quality_gate", gate["branch"], score=res.confidence,
                              detail=f"source={res.source}"))
    if gate.get("fail"):
        job.status = JobStatus.FAILED
        job.rationale = "Empty transcript - nothing to translate."
    elif not gate["ok"]:
        job.needs_review = True
    job.status = JobStatus.TRANSCRIBED if job.status != JobStatus.FAILED else job.status
    return job


def tool_translate(job: JobState, cfg: AppConfig, *, translator) -> JobState:
    """MT — translate the transcript (segment-wise when routed so)."""
    if job.status == JobStatus.FAILED:
        return job
    text = job.transcript
    if job.segmented:
        segs = policy.segments(text)
        job.n_segments = len(segs)
        outs = translator.translate_batch(segs) if segs else []
        job.translation = " ".join(outs).strip()
    else:
        job.translation = translator.translate(text)
    job.model_versions["mt"] = getattr(translator, "name", "?") + ":" + getattr(translator, "version", "?")
    job.status = JobStatus.TRANSLATED
    return job


def tool_verify(job: JobState, cfg: AppConfig, *, back_translator=None) -> JobState:
    """D3 — round-trip back-translation verification (skipped if no reverse translator)."""
    score = None
    if cfg.agent.verify_enabled and back_translator is not None and job.translation and job.transcript:
        try:
            back = back_translator.translate(job.translation)
            job.back_translation = back
            score = chrf([back], [job.transcript]) / 100.0   # 0..1
            job.verify_score = round(score, 4)
        except Exception as exc:
            logger.info("verify skipped (%s)", exc)
            score = None
    gate = policy.verify_gate(score, cfg.agent)
    job.add_decision(Decision("D3", "verify_gate", gate["branch"], score=job.verify_score,
                              detail="round-trip back-translation chrF"))
    if not gate["ok"]:
        job.needs_review = True
    return job


def tool_synthesize(job: JobState, cfg: AppConfig, *, tts=None, out_path: Optional[str] = None) -> JobState:
    """TTS + D4 audio-QA gate."""
    if not job.synth or job.status == JobStatus.FAILED or not job.translation:
        job.add_decision(Decision("D4", "audio_qa_gate", "skipped", detail="no synthesis requested"))
        return job
    from ..tts.synthesizer import load_tts_backend, save_wav
    backend = tts or load_tts_backend(cfg.tts)
    result = backend.synthesize(job.translation)
    job.tts_backend = result.backend
    job.audio_duration = round(result.duration, 3)
    if out_path:
        try:
            job.audio_path = save_wav(result, out_path)
        except Exception as exc:
            logger.info("audio save failed (%s)", exc)
    gate = policy.audio_qa_gate(job.translation, result.duration, cfg.agent)
    job.add_decision(Decision("D4", "audio_qa_gate", gate["branch"], score=gate.get("sec_per_char"),
                              detail=f"backend={result.backend}, dur={job.audio_duration}s"))
    if not gate["ok"]:
        job.needs_review = True
        job.metrics["audio_qa"] = gate["branch"]
    return job


def tool_finalize(job: JobState, cfg: AppConfig) -> JobState:
    """D5 — final confidence + needs_review."""
    verify_ok = job.verify_score is None or job.verify_score >= cfg.agent.verify_min_chrf
    audio_ok = "audio_qa" not in job.metrics
    gate = policy.final_gate(job.asr_confidence, verify_ok, audio_ok, cfg.agent)
    job.confidence = gate["confidence"]
    job.needs_review = job.needs_review or gate["needs_review"]
    job.add_decision(Decision("D5", "final_gate", gate["branch"], score=gate["confidence"],
                              detail=f"needs_review={job.needs_review}"))
    if job.status != JobStatus.FAILED:
        job.status = JobStatus.NEEDS_REVIEW if job.needs_review else JobStatus.COMPLETED
    if not job.rationale:
        job.rationale = (f"Translated {job.src_lang}->{job.tgt_lang} via {job.asr_source} ASR + "
                         f"{job.model_versions.get('mt','MT')}; confidence {job.confidence}.")
    return job


__all__ = ["tool_route", "tool_transcribe", "tool_translate", "tool_verify",
           "tool_synthesize", "tool_finalize"]
