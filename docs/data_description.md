# Data Description — Speech-to-Speech Translation (`s2st`, P13)

This project trains the **Machine-Translation (MT) core** of a cascade S2ST pipeline
(Whisper ASR -> trainable MT -> SpeechT5 TTS). Only the MT stage is fine-tuned; ASR
and TTS are pretrained and frozen. The default translation direction is
**French -> English (`fr_en`)**, which is configurable (e.g. `en_fr`, or any pair the
many-to-many core supports). The datasets below split cleanly into a **text corpus for
fine-tuning**, a **speech-translation corpus** for the end-to-end task, and a
**permissive evaluation set**. An offline seed lets the entire package run with no
audio, no `torch`, and no network.

## Datasets at a glance

| Dataset | HF id / config | Role | Fields used | License | Flag |
|---|---|---|---|---|---|
| Speech translation | `fixie-ai/covost2` — `fr_en` | End-to-end speech->text reference (FR audio + EN translation) | `audio`, `sentence` (FR source), `translation` (EN target) | CC-BY-NC-4.0 | NON-COMMERCIAL |
| Text MT corpus | `Helsinki-NLP/opus-100` — `en-fr` | Fine-tune the MT core | `translation.{en, fr}` | Unknown | LICENSE UNKNOWN |
| Evaluation | `google/fleurs` — `fr_fr` | Permissive eval / WER / ASR-BLEU | FR audio + transcripts | CC-BY-4.0 | Permissive |
| Offline seed | bundled in package | No-dependency runs, tests, demos | FR->EN sentence pairs + FR->EN dictionary | Project-internal | Clean |

## CoVoST 2 (`fr_en`) — speech-translation reference

The `fixie-ai/covost2` mirror is **self-contained**: it bundles the audio alongside the
text, so no separate Common Voice mp3 download is required. Each example carries the
French `audio`, the French `sentence` (ASR/source reference), and the English
`translation` (the gold target for the cascade). It anchors the end-to-end metrics —
ASR-BLEU (synthesize -> re-ASR -> BLEU vs reference) and WER for the ASR stage. Because
it is **CC-BY-NC-4.0**, it is flagged non-commercial and is not part of the clean
license path.

## OPUS-100 (`en-fr`) — fine-tuning corpus

`Helsinki-NLP/opus-100` provides abundant single-task parallel text as a
`translation` struct `{en, fr}`. This is the corpus that actually trains the MT core
(via HF `Seq2SeqTrainer`, metric chrF). Using clean text-only data to teach
translation, then reusing pretrained ASR/TTS, is the core advantage of the cascade.
Its license is **unknown**, so it is flagged accordingly.

## FLEURS (`fr_fr`) — permissive evaluation

`google/fleurs` (`fr_fr`) is **CC-BY-4.0** (permissive), making it a license-clean
source of French audio + transcripts for WER and pipeline-level evaluation, independent
of the non-commercial training data.

## Offline seed

So the package works with only `numpy`/`scikit-learn`/`pyyaml`/`pydantic`, a small set
of original **FR->EN sentence pairs** plus a **FR->EN dictionary** ship inside `s2st`.
These drive unit tests, demos, and the dictionary baseline with no audio, `torch`, or
network. On this seed the dictionary stand-in MT scores chrF ~80 vs an identity
copy-source floor of chrF ~26.

## License flags, consolidated

- **Clean path:** m2m100 (MIT) + SpeechT5 (MIT) + Whisper (Apache) + FLEURS (CC-BY-4.0).
- **Non-commercial flag:** CoVoST 2, MMS-TTS, NLLB, SeamlessM4T (all CC-BY-NC).
- **Unknown flag:** OPUS-100.

For live, reproducible numbers run **`s2st evaluate`** — the figures above are seed-level
references, not headline benchmark claims.
