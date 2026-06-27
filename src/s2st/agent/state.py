"""Shared state types for the speech-to-speech translation agent.

The agent is a deterministic finite-state machine; ``JobState`` carries the input,
each cascade stage's output (ASR transcript, MT translation, optional back-translation,
synthesized audio), and a full audit trail (``Decision`` records for D1-D5 + ``ToolTrace``
per tool call).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    TRANSCRIBED = "transcribed"
    TRANSLATED = "translated"
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"   # a quality gate fired: low ASR / verify / audio confidence
    FAILED = "failed"


@dataclass
class ToolTrace:
    tool: str
    ok: bool
    latency_ms: float
    summary: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"tool": self.tool, "ok": self.ok, "latency_ms": self.latency_ms,
                "summary": self.summary, "error": self.error}


@dataclass
class Decision:
    id: str               # D1..D5
    name: str
    branch: str
    score: Optional[float] = None
    detail: str = ""
    llm_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "branch": self.branch,
                "score": self.score, "detail": self.detail, "llm_used": self.llm_used}


@dataclass
class JobState:
    # ---- inputs --------------------------------------------------------------
    source: str = ""               # audio path OR text
    is_audio: Optional[bool] = None
    src_lang: str = "fr"
    tgt_lang: str = "en"
    synth: bool = True             # produce target audio?
    # ---- derived -------------------------------------------------------------
    status: JobStatus = JobStatus.PENDING
    segmented: bool = False
    n_segments: int = 1
    # ASR
    transcript: str = ""
    asr_confidence: Optional[float] = None
    asr_source: str = ""           # whisper | passthrough | error
    # MT
    translation: str = ""
    back_translation: str = ""
    verify_score: Optional[float] = None
    # TTS
    audio_path: str = ""
    audio_duration: Optional[float] = None
    tts_backend: str = ""
    # ---- outputs -------------------------------------------------------------
    confidence: Optional[float] = None
    needs_review: bool = False
    rationale: str = ""
    # ---- audit ---------------------------------------------------------------
    decisions: List[Decision] = field(default_factory=list)
    trace: List[ToolTrace] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    model_versions: Dict[str, str] = field(default_factory=dict)

    def add_trace(self, t: ToolTrace) -> None:
        self.trace.append(t)

    def add_decision(self, d: Decision) -> None:
        self.decisions.append(d)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_audio": self.is_audio, "src_lang": self.src_lang, "tgt_lang": self.tgt_lang,
            "status": self.status.value, "segmented": self.segmented, "n_segments": self.n_segments,
            "transcript": self.transcript, "asr_confidence": self.asr_confidence, "asr_source": self.asr_source,
            "translation": self.translation, "back_translation": self.back_translation,
            "verify_score": self.verify_score,
            "audio_path": self.audio_path, "audio_duration": self.audio_duration, "tts_backend": self.tts_backend,
            "confidence": self.confidence, "needs_review": self.needs_review, "rationale": self.rationale,
            "decisions": [d.to_dict() for d in self.decisions],
            "trace": [t.to_dict() for t in self.trace],
            "metrics": self.metrics, "model_versions": self.model_versions,
        }


__all__ = ["JobStatus", "ToolTrace", "Decision", "JobState"]
