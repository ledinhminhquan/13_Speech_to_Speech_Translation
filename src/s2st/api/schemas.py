"""Pydantic request/response schemas for the speech-to-speech translation API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TranslateTextRequest(BaseModel):
    text: str = Field(..., description="Source-language text to translate")
    synth: bool = Field(False, description="Also synthesize target-language audio")


class TranslateResponse(BaseModel):
    src_lang: str = ""
    tgt_lang: str = ""
    transcript: str = ""
    translation: str = ""
    back_translation: str = ""
    verify_score: Optional[float] = None
    confidence: Optional[float] = None
    needs_review: bool = False
    status: str = ""
    audio_path: str = ""
    audio_duration: Optional[float] = None
    tts_backend: str = ""
    rationale: str = ""
    decisions: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    model_versions: Dict[str, str] = {}
    disclaimer: str = "Machine translation — low-confidence output is flagged for human review."


class TranscribeResponse(BaseModel):
    transcript: str
    language: str = ""
    confidence: Optional[float] = None
    source: str = ""


class HealthResponse(BaseModel):
    status: str
    asr: str
    mt: str
    tts: str
    version: str


__all__ = ["TranslateTextRequest", "TranslateResponse", "TranscribeResponse", "HealthResponse"]
