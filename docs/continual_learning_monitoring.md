# Continual Learning & Monitoring

This document describes how the `s2st` cascade improves over time and how it is
watched in production. The guiding principle: **only the MT core is trained.**
ASR (Whisper) and TTS (SpeechT5) are *versioned and swapped*, never fine-tuned
in this loop. Live numbers come from running `s2st evaluate`.

## What can change, and how

| Stage | Model | Change mechanism |
|-------|-------|------------------|
| ASR | `openai/whisper-small` (frozen) | Version bump / model swap only |
| **MT** | `facebook/m2m100_418M` (trainable) | **Re-fine-tune loop (below)** |
| TTS | `microsoft/speecht5_tts` + HiFi-GAN (frozen) | Version bump / model swap only |

Treating ASR and TTS as swappable components keeps the loop cheap and
error-attributable: a regression is traced to *which* component version changed.

## The MT re-fine-tune loop

Triggered by **drift** (a rising needs-review rate) or by **explicit feedback**
(human-corrected translations collected from review).

1. **Collect** domain `(transcript, translation)` pairs from review queues and
   logged corrections — the same `{source, target}` shape as opus-100.
2. **Train** a candidate MT model with the resume-safe `Seq2SeqTrainer`
   (`get_last_checkpoint`, bf16/tf32, label smoothing, `predict_with_generate`,
   metric = chrF). New data is mixed with the base corpus to avoid catastrophic
   forgetting.
3. **Non-regression gate.** Evaluate the candidate on a frozen held-out set
   (CoVoST2 fr_en + FLEURS fr_fr). **Promote only if held-out chrF is
   non-regressing** versus the current `model_version`. BLEU and ASR-BLEU are
   checked as secondary guards.
4. **Promote** the candidate to a new `model_version`; the previous version is
   retained for instant rollback.

The zero-shot (un-fine-tuned) core remains the floor every candidate must beat,
exactly as reported by `s2st evaluate`.

## ASR / TTS versioning

ASR and TTS are pinned by version string and changed only by deliberate swap
(e.g. `whisper-small` -> `whisper-large-v3` on H100, or English-only SpeechT5
-> `facebook/mms-tts-<iso3>` for a new target language). Each swap is
re-evaluated end-to-end (WER for ASR, ASR-BLEU for the full pipeline) before it
replaces the pinned version. License flags travel with the version (MMS/Seamless
= CC-BY-NC).

## The monitor-log report

Production logging is **metadata-only** (speech is sensitive PII — no raw audio
retained). The monitor report tracks:

- **Needs-review rate** — share of requests the agent flagged (D2/D3/D5 gates).
- **Latency** — cascade wall-clock per request and per stage.
- **Quality** — chrF / BLEU / ASR-BLEU on sampled, reference-backed traffic.
- **Drift signal** — a **rising needs-review rate is the primary drift alarm**;
  it surfaces input-distribution shift before chrF moves.

## Alarm fatigue

Gate thresholds (confidence < 0.55, round-trip chrF < 0.30, final < 0.4) are
tuned so flags stay *actionable*. Too-loose thresholds bury reviewers in noise
and train them to ignore alerts; too-tight thresholds let garbage through.
Thresholds are reviewed against the realized review-queue volume, not set once.
The optional LLM brain only annotates a QA note — it never raises a flag on its
own, keeping the alarm surface deterministic.

## Monitoring vs observability

- **Monitoring** answers *"is it healthy?"* — the dashboards above (rates,
  latency, chrF) against known thresholds.
- **Observability** answers *"why did this request fail?"* — the per-request
  `ToolTrace` audit and the five-decision FSM log let an operator replay any
  request and attribute failure to ASR, MT, or TTS.

Monitoring catches drift in aggregate; observability explains the individual
case that monitoring flagged.
