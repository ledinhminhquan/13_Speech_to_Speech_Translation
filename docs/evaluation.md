# Evaluation Protocol & Baselines

This document defines how the **s2st** Speech-to-Speech Translation system is measured. The system is a cascade — frozen Whisper ASR -> a **trainable Machine-Translation core** -> frozen SpeechT5 TTS — so evaluation is layered: each stage is scored on its own, and then the full speech->speech pipeline is scored end-to-end. All live numbers come from running:

```bash
s2st evaluate
```

The text below states the protocol and the verified offline-seed numbers; for production figures, trust the CLI output, not this page.

## Metrics

| Metric | Stage | Tool | Why it is used |
| --- | --- | --- | --- |
| **chrF** | MT output | `sacrebleu` (pure-python fallback offline) | **Headline metric.** Character-n-gram F-score; robust on morphology, less brittle than BLEU at sentence level. |
| **BLEU** | MT output | `sacrebleu` | Standard MT comparability; reported alongside chrF. |
| **ASR-BLEU** | Full pipeline | synthesize -> re-ASR -> `sacrebleu` | End-to-end speech->speech quality: TTS audio is re-transcribed and BLEU'd vs the reference translation. |
| **WER** | ASR | edit distance | Word error rate of the frozen Whisper front-end (diagnostic, not tuned). |
| **Latency** | Cascade | wall-clock | Per-stage and total seconds-per-utterance. |
| **Needs-review rate** | Agent | FSM counters | Fraction of inputs the agent flags (D2/D3/D4/D5); a rising rate signals drift. |

chrF is the headline because the MT core is the only fine-tuned stage and chrF best reflects translation quality. ASR-BLEU is the honest end-to-end number — it absorbs ASR mistranscription and TTS distortion that pure MT scores hide.

## Baselines (the floors to beat)

The fine-tuned MT core is judged against three reference points, weakest to strongest:

1. **Identity / copy-source floor** — emit the source text unchanged. The absolute floor; any real translator must crush it.
2. **Dictionary word-lookup** — naive fr->en word substitution; a non-neural sanity baseline.
3. **Zero-shot MT (the floor to beat)** — the *un-fine-tuned* MT core (e.g. `facebook/m2m100_418M`) run as-is. This is the meaningful bar: fine-tuning is only justified if it beats its own zero-shot starting point on held-out data.

## The fine-tuned-beats-zero-shot story

The whole training argument reduces to one inequality: **fine-tuned chrF > zero-shot chrF on held-out data.** On the verified offline seed, the MT (dictionary stand-in) reaches **chrF ~80** versus the identity floor at **chrF ~26**, confirming the harness ranks a real translator far above the copy-source floor. On Colab with real models, the fine-tuned m2m100 beats the zero-shot baseline on CoVoST2 `fr_en` — run `s2st evaluate` for the live delta. If fine-tuning does *not* clear zero-shot, the model is not promoted (see continual-learning gate).

## Data splits & calibration

- **MT eval:** `fixie-ai/covost2` (`fr_en`) translations; FLEURS (`google/fleurs`, `fr_fr`, CC-BY-4.0) as a clean permissive cross-check.
- **Train corpus:** `Helsinki-NLP/opus-100` (`en-fr`).
- **Calibrate on held-out:** the agent's confidence thresholds (D2 ASR gate 0.55, D3 round-trip chrF 0.30, D5 final 0.40) are tuned on a held-out split, never the training data, so the needs-review rate is honest. Promotion requires **non-regressing held-out chrF**.

Reproduce everything offline (no audio/torch/network) via the seed fr->en pairs + dictionary; reproduce production numbers with `s2st evaluate`.
