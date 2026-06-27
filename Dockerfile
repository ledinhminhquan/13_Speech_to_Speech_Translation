# Multi-stage Docker image for s2st (CPU default).
# Installs core + serving + report extras; the heavy ML/audio libs (torch, transformers,
# sentence audio) are optional — the service answers in degraded mode (dictionary MT +
# passthrough ASR + placeholder TTS) without them. ffmpeg + libsndfile are needed for
# real Whisper/audio I/O.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    S2ST_ARTIFACTS_DIR=/data/artifacts \
    HF_HOME=/data/hf_cache \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[api,report]"

COPY configs ./configs
COPY sample_data ./sample_data

RUN mkdir -p /data/artifacts /data/hf_cache
EXPOSE 8000 7860

# default: REST API (+ /ui demo). Override CMD for the standalone Gradio demo.
CMD ["uvicorn", "s2st.api.app_combined:app", "--host", "0.0.0.0", "--port", "8000"]
