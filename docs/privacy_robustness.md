# Data Privacy & Robustness — s2st (P13 Speech-to-Speech Translation)

Speech is sensitive biometric PII and translation is a high-stakes aid: a wrong
output can mislead, and a recorded voice can identify a person. The s2st cascade
(Whisper ASR -> fine-tuned MT -> SpeechT5 TTS) is engineered so that privacy is
preserved by default and failures degrade gracefully rather than silently
producing confident garbage. Run `s2st evaluate` for live numbers.

## Data privacy — speech as sensitive PII

| Concern | Control in s2st |
|---|---|
| Voice is biometric identity | Output uses a **neutral synthetic voice** (SpeechT5 + a fixed CMU-Arctic x-vector). It is a generic TTS voice, **never a clone** of the speaker. |
| Audio at rest | **Local-path only** processing; uploaded audio is **transient** — held for the request, not persisted to disk or a database. |
| Logging leakage | **Metadata-only request logging** (timestamps, latency, decision codes, confidence). Raw audio and full transcripts are not logged. |
| Network exposure | Package runs **fully offline** (numpy/scikit-learn/pyyaml/pydantic core; heavy deps lazy). No transcript or audio is sent to a third party; the optional LLM brain is OFF by default. |
| Honest presentation | Low-confidence output is **flagged for human review**, never shown as a verified translation (see abstention below). |

## Robustness — defense in depth across the cascade

A cascade has the advantage of being **error-attributable**: we know whether
ASR, MT, or TTS failed, and a deterministic FSM places a gate at each boundary
so one stage's error cannot silently propagate downstream.

| Gate | Failure it stops | Threshold / action |
|---|---|---|
| **D2** ASR-quality gate | Error propagation — translating a bad transcript | Whisper `avg_logprob < -1.0` or `no_speech_prob > 0.6`; combined confidence `< 0.55` -> `needs_review`; empty transcript -> fail fast |
| **D3** translation-verification | Mistranslation | Round-trip back-translation chrF `< 0.30` -> flag low-confidence (skipped when no reverse translator) |
| **D4** audio-QA gate | Runaway / truncated audio | Synthesized seconds-per-char outside `[0.02, 0.25]` -> flag or re-synthesize |
| **D5** final-confidence gate | Compounded uncertainty | Combine signals; below `0.4` -> `needs_review` |

Long input (`>400` chars, D1) is segmented and translated sentence-wise so a
single overflow cannot derail the whole utterance. Every step emits a uniform
tool contract recorded in a **ToolTrace** audit, so any flagged result is fully
explainable after the fact.

## Graceful degradation & abstention

s2st never hard-crashes on a missing heavy dependency. Each stage has a
deterministic offline fallback so a valid result is always produced:

- **ASR** -> transcript heuristic + **text passthrough** (accept a transcript directly).
- **MT** -> **dictionary word-lookup** stand-in (offline seed: chrF ~80 vs identity-copy floor chrF ~26).
- **TTS** -> **deterministic placeholder waveform** (a valid WAV is always emitted).

When confidence falls below a gate threshold the system **abstains** — it returns
the best-effort output marked `needs_review` rather than asserting correctness.
A rising needs-review rate is treated as a drift signal, not hidden.

## License hygiene

The **clean default path is permissive**: m2m100-418M (MIT) + SpeechT5/HiFi-GAN +
x-vectors (MIT) + Whisper (Apache). Non-commercial assets are explicitly
**flagged, not silently mixed in**: CoVoST2 (CC-BY-NC-4.0), NLLB, MMS-TTS, and
the optional SeamlessM4T end-to-end engine all carry a CC-BY-NC notice; opus-100
is flagged license-unknown. FLEURS (CC-BY-4.0) is permissive for evaluation. The
non-commercial engines are never the default and are gated behind an explicit
flag.
