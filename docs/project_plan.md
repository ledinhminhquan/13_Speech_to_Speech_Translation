# Project Plan & Teamwork — `s2st` (P13)

**Project:** Speech-to-Speech Translation (S2ST) — cascade ASR -> trainable MT -> TTS
**Author:** Le Dinh Minh Quan (student 23127460), single-author project
**Course:** NLP in Industry — final assignment

## Objective

Ship a controllable, error-attributable S2ST system. The cascade is **pretrained
Whisper ASR -> a TRAINABLE Machine-Translation core -> pretrained SpeechT5 TTS**.
The MT model is the only fine-tuned stage (the NLP heart); ASR and TTS are frozen.
Default direction is French->English (configurable). A deterministic FSM agent
gates the pipeline with five decisions (D1–D5) and a uniform tool contract.

## Build Order

The build proceeds bottom-up so every layer is testable before the next is added.

| Phase | Deliverable | Notes |
|-------|-------------|-------|
| 1 | Config, logging, registry, **offline seed** | Env-var paths; fr->en sentence pairs + dictionary so the package runs with no audio/torch/network |
| 2 | Data layer | covost2 `fr_en` (train), opus-100 `en-fr` (MT corpus), fleurs `fr_fr` (eval); license flags wired |
| 3 | ASR / MT / TTS engines | Whisper (frozen), m2m100 core, SpeechT5+HiFi-GAN+x-vector; offline placeholders for each |
| 4 | **MT training + eval** | Seq2SeqTrainer, predict_with_generate, label smoothing, metric=chrF, resume-safe checkpoints |
| 5 | Agent FSM | D1 routing -> D2 ASR gate -> D3 round-trip verify -> D4 audio-QA -> D5 final-confidence; ToolTrace audit |
| 6 | API / UI / CLI | FastAPI endpoints, Gradio demo, ASCII-only CLI |
| 7 | Reports, monitoring, grading, autopilot | chrF/BLEU/ASR-BLEU/WER reports; drift = rising needs-review rate |

## Reproducibility

- **Env-var paths:** `S2ST_ARTIFACTS_DIR`, `S2ST_DATA_DIR`, `S2ST_MODEL_DIR`,
  `S2ST_RUN_DIR`, `HF_HOME` — no hardcoded paths.
- **Versioned JSON:** every run writes metrics and a `model_version` for promotion
  gating (promote only if held-out chrF is non-regressing).
- **Offline-testable:** core depends only on numpy / scikit-learn / pyyaml /
  pydantic; heavy deps (torch, transformers, soundfile) are lazy. The offline seed
  guarantees a valid translation and a valid WAV with no network.
- **CI no-GPU:** tests exercise the offline path end-to-end; GPU profiles
  (H100/A100/L4/T4, effective batch ~32 via grad-accum; T4 -> fp16) are opt-in.
  Verified offline seed: MT (dictionary stand-in) chrF ~80 vs identity floor ~26.

## Live Numbers

All headline numbers come from running `s2st evaluate` — chrF (headline) and BLEU
on MT output, ASR-BLEU for the full speech->speech path, WER for ASR, plus cascade
latency and agent needs-review rate. Do not cite static figures here; the report is
the source of truth.

## Teamwork

Single-author project. Le Dinh Minh Quan (23127460) owns all phases. The phased
build order doubles as the work-breakdown structure; each phase has its own offline
tests so progress is independently verifiable. License hygiene is tracked per asset
(clean path = m2m100 MIT + SpeechT5 MIT + Whisper Apache; CoVoST2 / MMS / Seamless
flagged CC-BY-NC, non-commercial).
