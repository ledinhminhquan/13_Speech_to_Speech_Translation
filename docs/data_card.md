# Data Card — Speech-to-Speech Translation (`s2st`, P13)

**Project:** P13 Speech-to-Speech Translation · **Author:** Le Dinh Minh Quan (23127460)
**Default direction:** French → English (configurable) · **Trainable stage:** the MT core only (ASR and TTS are pretrained/frozen).

This card documents every data source the cascade touches. The cascade is **Whisper ASR → trainable MT → SpeechT5 TTS**; only the MT core consumes training data. For live numbers, run `s2st evaluate`.

## Datasets at a glance

| Dataset id | Role | Task | Columns used | Languages | License | Flag |
|---|---|---|---|---|---|---|
| `fixie-ai/covost2` (config `fr_en`) | Speech-translation eval / demo source | speech → text translation | `audio`, `sentence` (fr source), `translation` (en target) | fr → en | CC-BY-NC-4.0 | **NON-COMMERCIAL** |
| `Helsinki-NLP/opus-100` (config `en-fr`) | MT fine-tuning corpus | text → text translation | `translation` struct `{en, fr}` | en ↔ fr | Unknown | **license unverified** |
| `google/fleurs` (config `fr_fr`) | Held-out eval | ASR / speech eval | `audio`, `transcription` | fr | CC-BY-4.0 | permissive |
| Offline seed (in-repo) | Default offline run | fr → en pairs + dictionary | source/target sentence pairs, fr→en lexicon | fr → en | project-internal | none |

The self-contained CoVoST2 mirror bundles its own audio, so **no separate Common Voice mp3 download is required**.

## Roles by stage

- **MT core (the only trainable stage):** fine-tuned on `opus-100 en-fr`. The corpus is text-only; it is the parallel signal that lifts the MT model above the zero-shot baseline.
- **Speech translation:** `covost2 fr_en` supplies aligned audio + source transcript + reference translation for end-to-end (ASR→MT→TTS) demos and ASR-BLEU.
- **Held-out eval:** `fleurs fr_fr` provides permissively-licensed French speech for ASR/WER without inheriting non-commercial terms.

## Offline seed

To guarantee the package runs with **no audio, no torch, and no network**, the repo ships:
- a small set of original **fr → en sentence pairs**, and
- a **fr → en dictionary** used by the dictionary word-lookup baseline.

With this seed the dictionary MT stand-in reaches **chrF ≈ 80** versus an identity copy-source floor of **chrF ≈ 26** (offline, verified). On Colab the fine-tuned m2m100 beats the un-fine-tuned zero-shot core. ASR is replaced by a transcript heuristic / text passthrough and TTS by a deterministic placeholder waveform, so a valid WAV is always produced.

## Splits

- `opus-100`: standard train / validation / test (train used for fine-tuning; validation drives early metrics).
- `covost2 fr_en` and `fleurs fr_fr`: provider `train` / `validation` / `test`; evaluation reports on `test`.
- Continual-learning held-out: collected domain pairs are split so a re-fine-tuned model is **promoted only if held-out chrF is non-regressing**.

## Preprocessing

- **Text:** tokenize with the active MT tokenizer; m2m100 uses `tokenizer.src_lang` + `forced_bos_token_id=get_lang_id(tgt)` (NLLB uses FLORES-200 codes `fra_Latn`/`eng_Latn`). Label smoothing applied during training.
- **Audio:** resampled to **16 kHz** mono for Whisper and SpeechT5; long input (> 400 chars) is segmented and translated sentence-wise (agent decision D1).
- **Metric:** chrF is the headline (sacrebleu, with a pure-python fallback offline); BLEU and ASR-BLEU/WER are secondary.

## Languages

Source **fr**, target **en** by default. The MT cores (m2m100 / NLLB / mBART-50) are multilingual, so other directions are configurable; SpeechT5 TTS is **English-only** (non-English targets would require `facebook/mms-tts-<iso3>`, itself CC-BY-NC).

## Known limitations and ethical notes

- **Non-commercial licensing:** CoVoST2 (and MMS/SeamlessM4T if enabled) are **CC-BY-NC** — flagged and **not for commercial use**. The license-clean training path is `opus-100` text + m2m100 (MIT) + Whisper (Apache) + SpeechT5 (MIT).
- **Unverified license:** `opus-100 en-fr` carries an **unknown** license flag; treat its terms as unconfirmed.
- **Speech is sensitive PII:** audio can identify speakers. The system logs **metadata only**, uses a **neutral synthetic voice (not a clone)**, and never stores raw audio beyond processing.
- **Domain / coverage skew:** opus-100 is web-mined and noisy; CoVoST2/FLEURS read-speech registers differ from spontaneous speech, so real-world WER/chrF will be lower than benchmark figures.
- **Translation is an aid, not ground truth:** low-confidence outputs (agent gates D2–D5) are flagged for **human review**, never presented as verified translations.
