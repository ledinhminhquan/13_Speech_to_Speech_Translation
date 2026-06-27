# Problem Definition & Business Value

**Project:** P13 — Speech-to-Speech Translation (S2ST) · package `s2st`
**Author:** Le Dinh Minh Quan (23127460) · NLP-in-Industry final assignment

## What S2ST is

Speech-to-Speech Translation takes spoken input in a source language and produces spoken output in a target language. `s2st` implements this as a **cascade** of three stages:

```
Whisper ASR (frozen)  ->  MT core (TRAINABLE)  ->  SpeechT5 TTS (frozen)
   speech -> text        source text -> target text     text -> speech
```

The default direction is **French -> English** (configurable). Only the **MT stage is fine-tuned**; ASR and TTS are pretrained and frozen.

## Cascade vs end-to-end

| Criterion | Cascade (default) | End-to-end (SeamlessM4T, optional) |
|---|---|---|
| Error attribution | Per-stage — know if ASR, MT, or TTS failed | Opaque, single black box |
| Controllability | Swap/version any stage independently | Monolithic |
| Data efficiency | Exploits abundant single-task corpora | Needs scarce paired speech-to-speech data |
| License hygiene | Clean path (m2m100 MIT + SpeechT5 MIT + Whisper Apache) | `facebook/seamless-m4t-v2-large` is CC-BY-NC (flagged) |

The cascade is the default because it is controllable, error-attributable, and license-clean. SeamlessM4T is an **optional** end-to-end engine, never the default.

## Why the MT stage is the NLP core

ASR and TTS are mature, solved-enough perception layers reused off the shelf. The **translation** step is where meaning is transformed — the linguistic reasoning that determines whether the output is faithful, fluent, and adequate. It is therefore the only stage we fine-tune (default `facebook/m2m100_418M`, MIT) and the locus of our baselines (zero-shot MT floor, dictionary lookup, identity copy), continual learning, and headline metrics. The MT core is the NLP heart of the system.

## Jobs To Be Done (by persona)

- **Traveller** — "When I speak to someone in another language, translate my speech into theirs in near real time so I can be understood." Values low latency and a clear flag when a translation is uncertain.
- **Media / localisation** — "Turn foreign-language audio into target-language audio for subtitling/dubbing pipelines." Values batch throughput and per-segment quality attribution.
- **Contact centre** — "Bridge agent and customer who speak different languages on a live call." Values the human-review gate so garbage is never presented as a verified translation.
- **Researcher** — "Benchmark and ablate ASR/MT/TTS stages independently on standard corpora." Values the cascade's error-attribution and swappable, versioned stages.

## Success metrics

| Metric | Measures | Stage |
|---|---|---|
| **chrF** (headline) | Translation quality, char-level | MT |
| BLEU | Translation quality, n-gram | MT |
| **ASR-BLEU** | Full speech-to-speech fidelity (synthesize -> re-ASR -> BLEU vs reference) | Pipeline |
| WER | Transcription accuracy | ASR |
| **Human-review rate** | Fraction of outputs the agent flags for review (a rising rate = drift) | Agent |

Cascade latency and the agent needs-review rate are also reported. The fine-tuned MT core must beat the zero-shot baseline (the floor to beat) and the identity copy floor. For live numbers, run **`s2st evaluate`**.

## Business value & ethics

`s2st` is a translation **aid**, not an authority: low-confidence output is flagged for human review, never presented as a verified translation. Speech is sensitive PII — logging is metadata-only and the synthetic voice is neutral, not a clone. License hygiene is enforced: the clean default path is fully permissive, while CoVoST2 / MMS / SeamlessM4T are flagged as CC-BY-NC (non-commercial).
