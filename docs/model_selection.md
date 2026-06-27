# Model Selection & Optimization

This document records the model choices for the **s2st** cascade and how the one trainable stage is optimized. The pipeline is **Whisper ASR -> trainable MT core -> SpeechT5 TTS**; only the MT core is fine-tuned. All numbers are produced by running `s2st evaluate` (live, not hard-coded here).

## 1. Trainable MT core (the NLP heart)

The MT model is the single fine-tuned stage, chosen for license cleanliness, controllability, and the abundance of single-task parallel text. Default direction is French->English (configurable).

| Model | License | Size | Lang handling | Role |
|---|---|---|---|---|
| **facebook/m2m100_418M** (default) | MIT | ~484M | `tokenizer.src_lang` + `forced_bos_token_id=get_lang_id(tgt)` | Many-to-many, clean-path default |
| facebook/nllb-200-distilled-600M | CC-BY-NC (flag) | ~600M | FLORES-200 codes `fra_Latn`/`eng_Latn` | Higher-quality alternative |
| facebook/mbart-large-50-many-to-many-mmt | MIT | ~611M | 50-lang codes | Many-to-many alternative |
| Helsinki-NLP/opus-mt-fr-en | Apache-2.0 | ~75M | single pair | Cheapest, fastest |

**Why m2m100_418M by default:** MIT-licensed (keeps the clean-path stack license-clean: m2m100 MIT + SpeechT5 MIT + Whisper Apache), many-to-many so direction is configurable, and small enough to fine-tune on modest GPUs.

### Baselines (the floors to beat)
- **Zero-shot MT** — the un-fine-tuned core; the floor fine-tuning must beat.
- **Dictionary word-lookup** — fr->en dictionary stand-in (runs fully offline).
- **Identity copy-source** — copies source to target; the absolute floor.

Verified offline seed: the dictionary stand-in reaches chrF ~80 against an identity floor of chrF ~26; on Colab the fine-tuned m2m100 beats the zero-shot baseline. See `s2st evaluate` for current chrF/BLEU.

## 2. ASR engine (pretrained, frozen)

- **openai/whisper-small** (Apache-2.0, multilingual) is the default; `-base` for light runs, `-large-v3` on H100.
- **Confidence signal** feeds the agent D2 gate: OpenAI defaults `avg_logprob` and `no_speech_prob` (flag if `avg_logprob < -1.0` or `no_speech_prob > 0.6`). Offline uses a transcript heuristic plus a text passthrough.

## 3. TTS engine (pretrained, frozen)

- **English targets:** microsoft/speecht5_tts + speecht5_hifigan + a Matthijs/cmu-arctic-xvectors 512-dim x-vector (all **MIT**, 16 kHz).
- **Non-English targets:** facebook/mms-tts-`<iso3>` (**CC-BY-NC**, flag).
- **Offline:** a deterministic placeholder waveform guarantees a valid WAV.

## 4. GPU profile table

| GPU | Precision | Notes |
|---|---|---|
| H100 / A100 | bf16 + tf32 | full speed; pairs with whisper-large-v3 |
| L4 | bf16 | mid-tier |
| T4 | **fp16** (no bf16) | smallest profile |

Effective batch size ~32 via gradient accumulation across profiles.

## 5. HF Seq2SeqTrainer settings

The MT core is fine-tuned with `Seq2SeqTrainer`:
- `predict_with_generate=True`; **metric = chrF** for checkpoint selection (headline), BLEU reported alongside.
- **bf16/tf32** on H100/A100/L4 (T4 falls back to fp16).
- **Label smoothing** for regularization.
- **Resume-safe** via `get_last_checkpoint` so interrupted runs continue cleanly.

Run `s2st evaluate` for live chrF/BLEU, ASR-BLEU, WER, latency, and the agent needs-review rate.
