# Model Card: `s2st` Speech-to-Speech Translation (Cascade)

**Project:** P13 — NLP in Industry final assignment
**Author:** Le Dinh Minh Quan (23127460)
**System:** `s2st` — controllable cascade S2ST with a fine-tuned MT core
**Card type:** Structured model card (cascade system + the only trainable stage, the MT model)

> Numbers below are illustrative of the verified offline seed. Reproduce live figures with `s2st evaluate`.

## Model Details

`s2st` is a **cascade**: pretrained **Whisper ASR → trainable Machine-Translation core → pretrained SpeechT5 TTS**. The MT core is the **only fine-tuned stage** — the NLP heart of the system. The cascade was chosen over end-to-end because it is **controllable, error-attributable** (you know whether ASR, MT, or TTS failed), **license-clean**, and exploits abundant single-task data. Default direction is **French → English** (configurable).

| Stage | Model (default) | License | Trained? |
|-------|-----------------|---------|----------|
| ASR | `openai/whisper-small` (-base light / -large-v3 H100) | Apache-2.0 | Frozen |
| **MT (core)** | `facebook/m2m100_418M` (~484M, many-to-many) | **MIT** | **Fine-tuned** |
| TTS (→English) | `microsoft/speecht5_tts` + `speecht5_hifigan` + CMU-Arctic x-vector (512-dim) | MIT | Frozen |

**MT alternatives:** `nllb-200-distilled-600M` (CC-BY-NC flag; codes `fra_Latn`/`eng_Latn`), `mbart-large-50-many-to-many-mmt`, single-pair `Helsinki-NLP/opus-mt-fr-en` (Apache, 75M, cheapest). m2m100 uses `tokenizer.src_lang` + `forced_bos_token_id=get_lang_id(tgt)`. **Optional end-to-end engine:** `facebook/seamless-m4t-v2-large` (CC-BY-NC, flagged) — never the default. Non-English TTS targets use `facebook/mms-tts-<iso3>` (CC-BY-NC, flagged).

A **deterministic FSM agent** wraps the cascade with five decision gates (D1 input routing, D2 ASR-quality gate, D3 round-trip verification, D4 audio-QA, D5 final-confidence) and a uniform tool contract with `ToolTrace` audit. An optional LLM brain (Anthropic, OFF by default) only annotates a QA note; it never changes the translation.

## Intended Use

- **In scope:** assistive fr→en (or configured pair) speech/text translation with confidence flagging and a decision trace.
- **Out of scope:** unattended high-stakes use (legal, medical, safety). Output is a **translation aid** — low-confidence results are flagged for human review, never presented as verified.
- **Users:** developers/researchers integrating S2ST via CLI, FastAPI, or Gradio.

## Factors

- **Languages/dialects:** default fr→en; m2m100/NLLB/mBART support many pairs. TTS is English-only via SpeechT5 (use MMS for other targets).
- **Conditions:** accent, background noise, and long inputs (>400 chars → segmented + translated sentence-wise) shift quality.

## Metrics & Quantitative Analyses

| Metric | What it measures | Tool |
|--------|------------------|------|
| **chrF** (headline) | MT output quality | sacrebleu (pure-python fallback) |
| BLEU | MT n-gram overlap | sacrebleu |
| ASR-BLEU | full speech→speech (synthesize → re-ASR → BLEU) | pipeline |
| WER | ASR accuracy | pipeline |

| System | chrF (seed) |
|--------|-------------|
| Fine-tuned MT core (dictionary stand-in offline) | ~80 |
| Identity copy-source floor | ~26 |
| Zero-shot (un-fine-tuned) MT | floor to beat |

On Colab the fine-tuned m2m100 **beats the zero-shot baseline**. Baselines: zero-shot MT, dictionary word-lookup, identity copy-source. Cascade **latency** and agent **needs-review rate** are also reported (a rising needs-review rate signals drift). Run `s2st evaluate` for current numbers.

## Training Data & Flags

| Corpus | Role | License (flag) |
|--------|------|----------------|
| `fixie-ai/covost2` (`fr_en`) | speech-translation (audio + `sentence` + `translation`) | **CC-BY-NC-4.0 — non-commercial** |
| `Helsinki-NLP/opus-100` (`en-fr`) | text MT fine-tuning ({en,fr}) | **unknown — flagged** |
| `google/fleurs` (`fr_fr`) | evaluation | CC-BY-4.0 (permissive) |
| Offline seed | fr→en pairs + fr→en dictionary | local |

Trained with HF `Seq2SeqTrainer` (bf16/tf32, `predict_with_generate`, label smoothing, **metric=chrF**, resume-safe `get_last_checkpoint`). GPU profiles H100/A100/L4/T4 (effective batch ~32 via grad-accum; T4 → fp16).

## Ethical Considerations

- **Human-in-the-loop:** low-confidence output flagged, never auto-trusted.
- **Speech is sensitive PII:** metadata-only logging; neutral synthetic voice (not a clone).
- **License hygiene:** CoVoST2/MMS/Seamless are CC-BY-NC (flagged non-commercial). **Clean commercial path** = m2m100 (MIT) + SpeechT5 (MIT) + Whisper (Apache).

## Caveats & Limitations

- **Error propagation:** ASR errors cascade into MT then TTS; the D2 gate (confidence < 0.55) mitigates by refusing to translate garbage.
- TTS default is **English-only**; non-English targets require MMS (NC license).
- D3 round-trip verification is skipped when no reverse translator is configured.
- Offline mode uses deterministic stand-ins (dictionary MT, placeholder waveform) so figures differ from GPU runs — always cite `s2st evaluate`.
