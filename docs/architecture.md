# Architecture

**Project:** P13 — Speech-to-Speech Translation (S2ST) · package `s2st`
**Author:** Le Dinh Minh Quan (23127460)

## The cascade

`s2st` is a **cascade**, not an end-to-end model. Three stages chain together, and only the middle stage is fine-tuned:

```
audio (fr) ─► ASR (Whisper, frozen) ─► text (fr) ─► MT (m2m100, TRAINABLE) ─► text (en) ─► TTS (SpeechT5, frozen) ─► audio (en)
```

| Stage | Default model | License | Role |
|-------|---------------|---------|------|
| ASR | `openai/whisper-small` | Apache-2.0 | Speech → source text (frozen, pretrained) |
| **MT** | `facebook/m2m100_418M` | **MIT** | **Source → target text (the fine-tuned NLP heart)** |
| TTS | `microsoft/speecht5_tts` + `speecht5_hifigan` + CMU-Arctic x-vector | MIT | Target text → speech (frozen, English-only) |

The default direction is **French → English** (configurable). We chose a cascade over end-to-end because it is **controllable**, **error-attributable** (we know whether ASR, MT, or TTS failed), **license-clean** (the clean path is all MIT/Apache), and it **exploits abundant single-task data** to fine-tune just the MT core. `facebook/seamless-m4t-v2-large` is available as an **optional** end-to-end engine (CC-BY-NC, flagged) but is **never the default**.

## Each stage is swappable

Every stage sits behind a **uniform interface**, so models are swapped by config, not code:

- **ASR** — `whisper-base` (light) / `whisper-large-v3` (H100).
- **MT** — `nllb-200-distilled-600M`, `mbart-large-50-many-to-many-mmt`, or the cheap single-pair `opus-mt-fr-en` (Apache, 75M).
- **TTS** — `facebook/mms-tts-<iso3>` for non-English targets (CC-BY-NC, flagged).

The cascade also wraps three **baselines** behind the same MT contract: zero-shot (un-fine-tuned) MT — the floor to beat — a dictionary word-lookup, and an identity copy-source floor.

## Offline vs. Colab paths

The package runs **fully offline** with only `numpy`, `scikit-learn`, `pyyaml`, `pydantic` (heavy deps are lazy-imported). Each stage has a no-dependency stand-in: ASR → transcript heuristic / text passthrough; MT → fr→en dictionary lookup; TTS → deterministic placeholder waveform (always a valid WAV). On **Colab (GPU)** the real Whisper/m2m100/SpeechT5 weights load and the fine-tuned m2m100 beats the zero-shot baseline. Run `s2st evaluate` for live numbers.

## Repo layout (`src/s2st`)

| Subpackage | Responsibility |
|------------|----------------|
| `data` | Loaders for CoVoST2 (fr_en), OPUS-100 (en-fr), FLEURS (fr_fr); offline seed pairs + dictionary |
| `models` | Model registry, config resolution, tokenizer/lang-code handling |
| `asr` | Whisper wrapper + confidence signal (avg_logprob / no_speech_prob); offline passthrough |
| `mt` | Trainable MT core + baselines, uniform translate interface |
| `tts` | SpeechT5/MMS wrappers + x-vector; offline placeholder synth |
| `training` | HF `Seq2SeqTrainer` (bf16/tf32, label smoothing, chrF, resume-safe checkpoints) |
| `agent` | Deterministic FSM (D1–D5 gates), uniform tool contract, `ToolTrace` audit |
| `api` | FastAPI endpoints + Gradio demo |
| `analysis` | chrF / BLEU / ASR-BLEU / WER metrics (pure-python fallback) |
| `autoreport` | Generated evaluation reports |
| `monitoring` | chrF/BLEU, human-review rate, latency; drift detection |
| `automation` | Continual-learning loop (collect → re-fine-tune → promote) |
| `grading` | Assignment-rubric self-checks |

## Data flow with the agent

The **agent** (deterministic FSM) wraps the cascade with five decision gates: **D1** input routing (text skips ASR; long input segmented), **D2** ASR-quality gate (confidence < 0.55 → `needs_review`), **D3** translation-verification (round-trip chrF < 0.30 → flag), **D4** audio-QA (seconds-per-char outside [0.02, 0.25] → re-synth), **D5** final-confidence gate (combined < 0.4 → `needs_review`). Low-confidence output is always flagged for human review, never presented as verified.
