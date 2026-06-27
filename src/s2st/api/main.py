"""FastAPI service for the speech-to-speech translation system.

Endpoints
---------
* ``GET  /healthz`` / ``GET /readyz`` / ``GET /version``
* ``POST /translate-text``   – text -> {translation, [audio]}  (fast, no ASR)
* ``POST /translate-speech`` – audio file -> {transcript, translation, audio}  (full cascade)
* ``POST /transcribe``       – audio file -> {transcript}  (ASR only)

The audio-upload routes are registered only when ``python-multipart`` is importable
(so ``api.main`` imports anywhere). Low-confidence output is flagged for human review.
"""

from __future__ import annotations

from importlib.util import find_spec

from fastapi import FastAPI, HTTPException

from .. import __version__
from ..logging_utils import get_logger
from .dependencies import get_agent, get_config
from .schemas import (HealthResponse, TranscribeResponse, TranslateResponse,
                      TranslateTextRequest)

logger = get_logger(__name__)
cfg = get_config()
app = FastAPI(title=cfg.serving.api_title, version=cfg.serving.api_version)

_HAS_MULTIPART = find_spec("multipart") is not None or find_spec("python_multipart") is not None


def _resp(sd: dict) -> TranslateResponse:
    return TranslateResponse(
        src_lang=sd["src_lang"], tgt_lang=sd["tgt_lang"], transcript=sd["transcript"],
        translation=sd["translation"], back_translation=sd["back_translation"],
        verify_score=sd["verify_score"], confidence=sd["confidence"], needs_review=sd["needs_review"],
        status=sd["status"], audio_path=sd["audio_path"], audio_duration=sd["audio_duration"],
        tts_backend=sd["tts_backend"], rationale=sd["rationale"], decisions=sd["decisions"],
        trace=sd["trace"], metrics=sd["metrics"], model_versions=sd["model_versions"])


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    agent = get_agent()
    return HealthResponse(status="ok", asr=cfg.asr.model, mt=getattr(agent.translator, "name", "?"),
                          tts=cfg.tts.backend, version=__version__)


@app.get("/readyz")
def readyz() -> dict:
    get_agent()
    return {"status": "ready"}


@app.get("/version")
def version() -> dict:
    agent = get_agent()
    return {"app": __version__, "mt": getattr(agent.translator, "version", "?"),
            "asr": cfg.asr.model, "tts": cfg.tts.backend,
            "direction": f"{cfg.mt.src_lang}->{cfg.mt.tgt_lang}", "model_version": cfg.serving.model_version}


@app.post("/translate-text", response_model=TranslateResponse)
def translate_text(req: TranslateTextRequest) -> TranslateResponse:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="provide text")
    agent = get_agent()
    job = agent.run(req.text, is_audio=False, synth=req.synth, save=True)
    return _resp(job.to_dict())


if _HAS_MULTIPART:
    from fastapi import File, UploadFile
    import shutil
    import tempfile

    def _save_upload(file: "UploadFile") -> str:
        suffix = "." + (file.filename or "audio.wav").split(".")[-1]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        with tmp as fh:
            shutil.copyfileobj(file.file, fh)
        return tmp.name

    @app.post("/translate-speech", response_model=TranslateResponse)
    def translate_speech(file: "UploadFile" = File(...), synth: bool = True) -> TranslateResponse:
        path = _save_upload(file)
        agent = get_agent()
        job = agent.run(path, is_audio=True, synth=synth, save=True)
        return _resp(job.to_dict())

    @app.post("/transcribe", response_model=TranscribeResponse)
    def transcribe(file: "UploadFile" = File(...)) -> TranscribeResponse:
        from ..asr.transcriber import transcribe_input
        path = _save_upload(file)
        res = transcribe_input(path, cfg.asr, is_audio=True)
        return TranscribeResponse(transcript=res.text, language=res.language,
                                  confidence=res.confidence, source=res.source)
else:  # pragma: no cover
    logger.info("python-multipart not installed; audio-upload routes disabled "
                "(/translate-text still works).")


__all__ = ["app"]
