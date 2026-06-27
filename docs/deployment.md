# Deployment

The `s2st` package ships two interchangeable front-ends over the same cascade
(Whisper ASR -> fine-tuned MT core -> SpeechT5 TTS) plus the deterministic agent
FSM: a **FastAPI** service for programmatic use and a **Gradio** demo for humans.
Both reuse identical pipeline code, so a request behaves the same whether it
arrives over HTTP or the browser. Run `s2st evaluate` for live, machine-specific
numbers; the figures below are operational guidance, not benchmarks.

## FastAPI endpoints

| Method | Path | Request | Response (shape) |
|---|---|---|---|
| POST | `/translate-text` | `{ "text": str, "src_lang"?: str, "tgt_lang"?: str }` | `{ "translation": str, "confidence": float, "needs_review": bool, "trace": [ToolTrace] }` |
| POST | `/translate-speech` | multipart `file` (audio) + form `tgt_lang`? | `{ "transcript": str, "translation": str, "audio_b64": str, "confidence": float, "needs_review": bool, "trace": [...] }` |
| POST | `/transcribe` | multipart `file` (audio) | `{ "transcript": str, "avg_logprob": float, "no_speech_prob": float }` |
| GET | `/healthz` | — | `{ "status": "ok" }` |
| GET | `/version` | — | `{ "package": "s2st", "model_version": str, "mt_model": str, "asr_model": str, "tts_model": str }` |

`/translate-speech` is **registered only when `python-multipart` is installed**;
without it the route is silently omitted so the service still starts (text path
remains fully functional). Every response carries the agent's `needs_review` flag
and the full `trace` (the D1–D5 decision audit), so callers can route flagged
output to a reviewer instead of trusting it blindly.

## Gradio demo

A two-tab UI: a **text** tab (type source, get translation) and a
**mic/file** tab (record or upload audio, get transcript + translated speech).
Both surfaces render the **decision trace** and the `needs_review` banner, making
the ASR/MT/TTS gates visible to non-technical users.

## Docker + Hugging Face Space

The image installs `ffmpeg` and `libsndfile` — required for **real audio**
decode/encode. The HF Space mirrors the Docker entrypoint. The clean license
path (m2m100 MIT + SpeechT5 MIT + Whisper Apache) is the default published
config; CC-BY-NC engines (CoVoST2 data, MMS, SeamlessM4T) stay flagged and off.

## Lazy deps and offline degradation

Core import needs only `numpy / scikit-learn / pyyaml / pydantic`; torch,
transformers, soundfile and friends are imported lazily on first use. With no
audio stack the API still answers `/translate-text`, `/healthz`, `/version`, and
TTS falls back to a deterministic placeholder waveform so a valid WAV is always
returned — the service degrades, it does not crash.

## Logging, versioning, latency

- **Metadata-only logging.** We log request shape, latency, language pair,
  confidence and `needs_review` — never raw audio or transcript text (speech is
  sensitive PII).
- **`model_version` pinning.** `/version` returns the active version; promotion
  via continual learning mints a new `model_version` so deployments are
  reproducible and rollback-safe.
- **Latency.** Cascade adds ASR + MT + TTS stages; MT dominates on CPU. Inputs
  over 400 chars are segmented and translated sentence-wise (D1). Use a GPU
  profile (H100/A100/L4/T4) for interactive latency; see `s2st evaluate` for
  measured end-to-end and per-stage timings.
