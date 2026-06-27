# P13 — Speech-to-Speech Translation (`s2st`) — DESIGN BRIEF

> Saved to `D:\NLP Industry Projects\13_Speech_to_Speech_Translation\docs\DESIGN_BRIEF.md`.
> Production repo + H100 Colab notebook for a **cascade Speech-to-Speech Translation** system whose only trainable NLP core is the **MT stage**. ASR and TTS are pretrained/frozen.
>
> **Status of facts.** Every HF id, license, config, column, size, and param count below was verified live on the HF Hub by the five upstream research reports (A datasets, B MT, C ASR+TTS, D agentic+Seamless, E deploy+eval). Items the reports could not pin exactly are tagged **[UNVERIFIED]**. License risks are tagged **[FLAG: …]**. Do not silently "upgrade" any flagged license.
> **Verification date of upstream facts:** 2026-06-27 (authenticated HF user `ledinhminhquan`).

---

## 1. Problem & Scope

### 1.1 What we build
**Speech-to-Speech Translation (S2ST)** delivered as a **CASCADE** of three independent stages:

```
INGEST → ASR (frozen) → MT (TRAINABLE CORE) → TTS (frozen) → ASSEMBLE → audio out
```

- **ASR** (automatic speech recognition): source audio → source transcript. **Pretrained, never fine-tuned** (Whisper).
- **MT** (machine translation): source transcript → target text. **This is the only trainable NLP core** — fine-tuned with HF `Seq2SeqTrainer` on parallel text. Everything in this project's "training" story is the MT stage.
- **TTS** (text-to-speech): target text → target audio. **Pretrained, never fine-tuned** (SpeechT5 for English out; MMS-TTS for other targets).

### 1.2 Default direction (configurable)
- **Default direction: French → English (`fr → en`).** Chosen because the primary speech-translation dataset (CoVoST 2 `fr_en`) and the cleanest MIT-licensed English TTS (SpeechT5) line up for `fr → en`.
- **Configurable.** Direction is driven by config: CoVoST 2 uses `{src}_{tgt}` (`fr_en`, `de_en`, `es_en`, …); OPUS-100 is English-centric `en-{xx}`; FLEURS uses `{lang}_{region}` (`fr_fr`, `de_de`, `es_419`). Targets other than English force the TTS engine onto MMS-TTS (see §3 / §7 flags).

### 1.3 Why cascade (not end-to-end) by default
Cascade is the rational default for a **QA-able, debuggable, commercially-licensable** product:
- **Pros:** three independently trainable/swappable modules; error-attributable (know if a failure is ASR vs MT vs TTS); exploits abundant single-task data (ASR corpora, parallel text, TTS corpora); easy to swap permissively-licensed components; strong on morphology/word-reordering.
- **Cons:** error propagation (ASR errors feed MT), higher latency, loses source prosody/paralinguistics, no speaker-voice preservation by default.

The literature ("Cascade vs Direct: Do the differences still make a difference?", ACL 2021) shows the quality gap has largely closed; direct families (Translatotron 1/2/3; Meta UnitY → SeamlessM4T) win on latency/prosody/voice-preservation but are data-sparse, compute-heavy, and opaque (no inspectable intermediate). The opacity is exactly why the cascade + a deterministic QA agent (§4) is more valuable for this assignment.

### 1.4 SeamlessM4T — OPTIONAL end-to-end alternative [FLAG: NON-COMMERCIAL]
Exposed behind `--engine seamless` (off by default), and as a **cross-check oracle** for the cascade's intermediate text — **never the default commercial path.**

| Field | `facebook/seamless-m4t-v2-large` | `facebook/hf-seamless-m4t-medium` (v1) |
|---|---|---|
| Resolves | yes | yes |
| Params / disk | ~2.3B, ~5.82 GB (fp16) | ~1.2B, ~4.8 GB |
| **License** | **`cc-by-nc-4.0`** — **[FLAG: NON-COMMERCIAL]** | **`cc-by-nc-4.0`** — **[FLAG: NON-COMMERCIAL]** |
| Languages | 101 speech-in, 96 text-in/out, 35 speech-out | smaller coverage, same task set |
| Output audio | 16 kHz (`model.config.sampling_rate == 16000`) | 16 kHz |
| Input audio | must be 16 kHz mono (resample first) | 16 kHz |
| Architecture | UnitY2 / Multitask-UnitY2 (Conformer speech enc → text enc-dec → non-autoregressive T2U → HiFi-GAN). One checkpoint = S2ST, S2TT, T2ST, T2TT, ASR | — |

**API (transformers `SeamlessM4Tv2Model`):** `AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")` + `SeamlessM4Tv2Model.from_pretrained(...)`. Generate args: `tgt_lang` (3-letter, e.g. `"fra"`, `"eng"`), `generate_speech` (default `True`; `False` for text-only S2TT), `speaker_id` (default 0), `return_intermediate_token_ids` (audio + translated text together), prefixed kwargs `text_*` / `speech_*` (e.g. `text_num_beams=4`, `speech_do_sample=True`, `speech_temperature=0.6`). Speech output contract: tuple `(waveforms[batch, seq], waveform_lengths)`. Lighter task sub-models share the code: `SeamlessM4Tv2ForSpeechToSpeech`, `SeamlessM4Tv2ForSpeechToText`, `SeamlessM4Tv2ForTextToSpeech`, `SeamlessM4Tv2ForTextToText`.

---

## 2. Datasets

All ids resolved live on the Hub. **Direction codes differ per dataset** — keep this in config.

### 2.1 Primary speech-translation dataset (fr→en) — CoVoST 2 [FLAG: NON-COMMERCIAL]

| Field | Value |
|---|---|
| **EXACT id (recommended, parquet mirror)** | **`fixie-ai/covost2`** — RESOLVES; audio embedded; Viewer works |
| EXACT id (canonical/official) | `facebook/covost2` — RESOLVES; needs Common Voice fr mp3s supplied separately |
| Alt id that FAILS | `covost2` — does NOT resolve (use the `facebook/` or `fixie-ai/` prefix) |
| Config (default) | `fr_en` (direction-coded `{src}_{tgt}`; also `de_en`, `es_en`, `ca_en`, `it_en`, `ru_en`, `zh-CN_en`, … 21 XX→en + 15 en→XX) |
| Columns | `client_id`, `file`, `audio` (16 kHz), `sentence` (source transcript, fr), `translation` (target, en), `id` |
| `fr_en` sizes | train ~207.4K, validation ~14.8K, test ~14.8K rows |
| **LICENSE** | **`cc-by-nc-4.0`** — **[FLAG: NON-COMMERCIAL].** CoVoST 2 translation labels are CC-BY-NC-4.0 (the NC restriction governs the dataset); underlying Common Voice audio is CC0. The `fixie-ai` mirror declares **no license tag** → treat as inheriting CC-BY-NC → **[FLAG: NON-COMMERCIAL].** |
| Gating | Not gated (mirror). |
| Viewer caveat | `facebook/covost2` uses a custom loader script → HF Dataset Viewer blocked (501). Loads via `datasets.load_dataset("facebook/covost2","fr_en",data_dir=...)` but **also requires the matching Common Voice fr audio**. The `fixie-ai` mirror avoids this (audio embedded). |

**Decision:** default to `fixie-ai/covost2` `fr_en` (self-contained, Viewer-verified). Document the NC flag prominently.

### 2.2 Common Voice (source audio backing CoVoST 2) — context only

| id | State |
|---|---|
| `mozilla-foundation/common_voice_17_0` | RESOLVES but **EMPTY/DEPRECATED** (Mozilla moved CV to "Mozilla Data Collective" effective Oct 2025; Viewer "dataset is empty"; no license tag) |
| `mozilla-foundation/common_voice_16_1` | does NOT resolve (404) |
| `mozilla-foundation/common_voice_13_0` | RESOLVES but also deprecated/empty |
| **Working alternatives** | `fsicoli/common_voice_17_0` (unofficial full mirror, 90+ langs incl. `fr`, **not gated**); `fixie-ai/common_voice_17_0` (CC0, parquet, Viewer works) |
| LICENSE | Common Voice content is **`cc0-1.0`** (public domain, permissive) |

**Practical implication:** because the official Mozilla CV repos are gone from HF, prefer the self-contained `fixie-ai/covost2` mirror so you never have to source CV mp3s separately.

### 2.3 Text MT corpus to fine-tune the MT core (fr↔en)

| EXACT id | Resolves | Config | Columns / feature | Sizes | License |
|---|---|---|---|---|---|
| **`Helsinki-NLP/opus-100`** (recommended for speed) | yes | **`en-fr`** (English-centric; pair is `en-fr`, swap src/tgt for `fr→en`) | `translation` struct `{en, fr}` | train **1.0M**, val 2.0K, test 2.0K | **`unknown`** — **[FLAG: UNKNOWN LICENSE]** |
| **`wmt/wmt14`** (canonical; `wmt14` redirects) (recommended for scale) | yes | **`fr-en`** | `translation` struct `{fr, en}` | train **~40.8M** (10M<n<100M), val ~3.0K, test ~3.0K | **`unknown`** — **[FLAG: UNKNOWN LICENSE]** |
| `Helsinki-NLP/kde4` | yes | e.g. `en-fr` | `translation` `{src,tgt}` | ~100K–1M class | **`unknown`** — **[FLAG]** |
| `IWSLT/iwslt2017` (TED transcripts — closest to spoken style) | yes | `iwslt2017-fr-en` | `translation` `{fr,en}` | 1M<n<10M | **`cc-by-nc-nd-4.0`** — **[FLAG: NON-COMMERCIAL + NO-DERIVS]**; needs `trust_remote_code` (Viewer 501) |

**Decision:** default fine-tune corpus = `Helsinki-NLP/opus-100` `en-fr` (clean 1M-pair, fast, Viewer-verified). Use a subsampled slice of `wmt/wmt14` `fr-en` (~40.8M, ~7.8GB — must subsample for T4) when you want scale. IWSLT2017 is the best topical match to spoken transcripts but is CC-BY-NC-ND (research-only, no derivatives) — flag if used. **All four carry no clearly-permissive license tag; document this.** Note OPUS-100's column order is `{en, fr}` (swap source/target so you train `fr → en`).

### 2.4 Eval set — FLEURS (speech) + FLORES+ (text reference)

| EXACT id | Resolves | Config | Columns | `fr_fr` sizes | License / gating |
|---|---|---|---|---|---|
| **`google/fleurs`** (primary eval) | yes | **`fr_fr`** (also `de_de`, `es_419`, …, `all`) | `id, num_samples, path, audio[16kHz], transcription, raw_transcription, gender, lang_id, language, lang_group_id` | train ~3.2K, val 289, test 676 | **`cc-by-4.0`** — **PERMISSIVE, ungated** |
| `openlanguagedata/flores_plus` (text-MT BLEU/chrF reference) | yes | per-lang scripts (`fra_Latn`, `eng_Latn`) | text translation | gated (Viewer blocked) | **`cc-by-sa-4.0`** — **[FLAG: SHARE-ALIKE]** + **🔒 GATED** |
| `facebook/flores` (FLORES-200, deprecated) | yes | `fra_Latn`, etc. | text | gated | `cc-by-sa-4.0` + 🔒 GATED |

**Decision:** end-to-end S2ST eval on `google/fleurs` `fr_fr` (parallel audio + `transcription`, CC-BY-4.0, ungated). For pure text-MT BLEU/chrF references, FLORES+ (`openlanguagedata/flores_plus`, `fra_Latn`/`eng_Latn`) is best but **🔒 GATED + CC-BY-SA share-alike** — flag and request access.

### 2.5 Ready-made S2ST corpus with target AUDIO — optional

| Field | Value |
|---|---|
| id | `google/cvss` — RESOLVES |
| What | Massively-multilingual XX→English speech-**to-speech** (21 langs → en target audio); built on CoVoST 2 source audio + synthesized English target speech |
| Configs/columns | Custom loader → Viewer blocked (501); not exposed via API (`datasets` script) |
| LICENSE | **`cc-by-4.0`** — PERMISSIVE (source audio still traces to CoVoST 2 / Common Voice lineage) |

Not needed for a cascade (we synthesize English with our own TTS), but useful if true target-speech references are ever wanted.

### 2.6 License/gating flags summary (datasets)
- **CoVoST 2** (+ `fixie-ai` mirror, + `google/cvss` source lineage) = **CC-BY-NC non-commercial.**
- **OPUS-100, WMT14, KDE4** = **license unknown.** **IWSLT2017** = **CC-BY-NC-ND (NC + no-derivs).**
- **FLORES / FLORES+** = **gated + CC-BY-SA share-alike.**
- Official Mozilla Common Voice HF repos = **deprecated/empty** (use CC0 community mirrors).
- Cleanly permissive + ungated: **`google/fleurs` (CC-BY-4.0)** and **`google/cvss` (CC-BY-4.0)** only.

---

## 3. Models

### 3.1 The TRAINABLE MT core (the only fine-tuned stage)

| # | EXACT id | Resolves | License (flag) | Params | Arch / many-to-many | Lang specification |
|---|---|:--:|---|---|---|---|
| 1 (**DEFAULT, permissive**) | **`facebook/m2m100_418M`** | yes | **`mit`** — PERMISSIVE (ideal) | ~484M actual (name=418M, embedding-excl.); Hub safetensors-param field empty (.bin weights) **[UNVERIFIED exact int]** | `m2m_100`, `AutoModelForSeq2SeqLM`; **yes**, 100 langs, direct any→any | `tokenizer.src_lang="fr"`; generate with `forced_bos_token_id=tokenizer.get_lang_id("en")` |
| 2 (**STRONG-NC option**) | **`facebook/nllb-200-distilled-600M`** | yes | **`cc-by-nc-4.0`** — **[FLAG: NON-COMMERCIAL]** | ~615M (name=600M); param field empty **[UNVERIFIED exact int]** | `m2m_100`, `AutoModelForSeq2SeqLM`; **yes**, 200 langs | FLORES-200 codes: `src_lang="fra_Latn"`, `tgt_lang="eng_Latn"`; `forced_bos_token_id = convert_tokens_to_ids("eng_Latn")` |
| 3 | `facebook/mbart-large-50-many-to-many-mmt` | yes | **no license tag — [FLAG: UNKNOWN]** | **611.1M** (Hub-reported) | `mbart`, `AutoModelForSeq2SeqLM`; yes, 50 langs | mBART-50 codes: `src_lang="fr_XX"`, `tgt_lang="en_XX"`; `forced_bos_token_id = lang_code_to_id["en_XX"]` |
| 4a (**baseline-to-beat / single-pair**) | **`Helsinki-NLP/opus-mt-fr-en`** | yes | **`apache-2.0`** — PERMISSIVE | **75.2M** (Hub-reported) | `marian`; **NO** (single pair fr→en) | no lang codes; direction baked into checkpoint |
| 4b | `Helsinki-NLP/opus-mt-en-fr` | yes | **`apache-2.0`** — PERMISSIVE | ~75M (field empty) **[UNVERIFIED exact int]** | `marian`; single pair en→fr | no lang codes |
| 5 | `google/madlad400-3b-mt` | yes | **`apache-2.0`** — PERMISSIVE | **2940.4M (~2.94B)** (Hub-reported) | `t5`; yes, 400+ langs | T5 prefix `<2xx>`, e.g. `"<2en> Bonjour"`. **TOO BIG for T4 full fine-tune** — zero-shot/LoRA on A100+ only |
| 6a | `google/mt5-small` | yes | **`apache-2.0`** — PERMISSIVE | ~300M (field empty) **[UNVERIFIED exact int]** | `mt5`; generic seq2seq (needs fine-tune to translate) | task prefix you define |
| 6b | `google-t5/t5-small` (canonical; `t5-small` redirects) | yes | **`apache-2.0`** — PERMISSIVE | **60.5M** (Hub-reported) | `t5`; English-centric | prefix e.g. `"translate English to French: …"`. **en→{fr,ro,de} only — cannot do fr→en zero-shot** |

> **[UNVERIFIED] note (param ints):** `m2m100_418M`, `nllb-200-distilled-600M`, `mt5-small`, `opus-mt-en-fr` ship `.bin` weights without a safetensors index, so the Hub's safetensors-derived param field is blank. Sizes are unambiguous from names/architecture but the exact integer was not pulled (the `hf_hub_query` tool failed repeatedly with proxy errors). All other facts above are Hub-verified via `hub_repo_details`.

**DEFAULT MT core: `facebook/m2m100_418M` (MIT).** Most permissive, true many-to-many, direct `fr→en` without pivoting, T4-trainable, clean `forced_bos_token_id` control. Positional limit 1024; use `max_length=128` (train) / up to ~200 (generate) for sentence-level transcripts.

> **Report-E divergence (flagged):** Report E's deploy/training brief writes its examples against **`facebook/nllb-200-distilled-600M`** as the fine-tuned core (FLORES-200 codes `eng_Latn`/`vie_Latn`, etc.). That is the **STRONG-NC option (#2 above)** — **[FLAG: CC-BY-NC-4.0 NON-COMMERCIAL].** For a commercially-clean default, use the MIT `m2m100_418M`; reserve NLLB for research/the assignment and document the restriction. The training recipe (§5, `Seq2SeqTrainer`) is identical either way; only the lang-code scheme changes.

### 3.2 Baseline (the floor to beat)
- **Zero-shot MT:** the un-fine-tuned MT core itself (`m2m100_418M` zero-shot, or NLLB zero-shot) run on the test split first; record BLEU/chrF; the fine-tuned model must beat this to justify training. Single-pair `Helsinki-NLP/opus-mt-fr-en` (Apache-2.0, 75.2M) is also a strong zero-shot baseline-to-beat and the cheapest to fine-tune.
- **Identity / dictionary floor:** copy source text as the "translation" (BLEU ≈ 0 for distant pairs), or a word-by-word dictionary lookup over the seed phrase pairs — establishes the no-translation floor. (Used by the offline fallback path, §7.)

### 3.3 ASR engine (pretrained, frozen) — Whisper

| Exact id | Resolves | Params | Languages | License | Flag |
|---|:--:|---|---|---|---|
| **`openai/whisper-small`** (**DEFAULT**) | yes | 241.7M | 99 (multilingual) | **`apache-2.0`** | clean |
| `openai/whisper-base` (light/fast) | yes | 72.6M | 99 | **`apache-2.0`** | clean |
| `openai/whisper-large-v3` (high-accuracy) | yes | 1543.5M | 99 | **`apache-2.0`** | clean |
| `distil-whisper/distil-large-v3` | yes | 756.4M | **English-only** | **`mit`** | clean but EN-only (use only for EN-source fallback) |

`AutoModelForSpeechSeq2Seq`, arch `whisper`, task `automatic-speech-recognition`. Whisper transcribes the source language and can auto-detect it.

**ASR confidence signal for the agent quality gate (D2):**
- Per-segment `avg_logprob` (mean token log-prob) and `no_speech_prob` (prob of `<|nospeech|>`): obtain via `model.generate(..., return_timestamps=True)` or `pipeline(..., return_timestamps=True, return_dict_in_generate=True)`. **OpenAI defaults:** reject/flag if `avg_logprob < -1.0` OR `no_speech_prob > 0.6`.
- Token-level logprobs: `model.generate(**inputs, return_dict_in_generate=True, output_scores=True)` → `outputs.scores` (per-step logits); apply log-softmax + gather the chosen token → per-token logprob → average. This is the documented way to compute a thresholdable confidence number.

> Report E also mentions `faster-whisper` (CTranslate2, INT8) to fit ~3–4 GB on small GPUs, and an auto-downgrade large-v3 → medium (769M) → small (244M) on L4/T4. Treat `faster-whisper` as an optional serving optimization.

### 3.4 TTS engine (pretrained, frozen) — depends on TARGET language

**For X → English (the default `fr→en`): SpeechT5 (all MIT, commercial-safe).**

| Exact id | Type | Resolves | Languages | License | Flag |
|---|---|:--:|---|---|---|
| **`microsoft/speecht5_tts`** | acoustic model | yes | **English-only** (LibriTTS) | **`mit`** | clean, EN-only |
| **`microsoft/speecht5_hifigan`** | vocoder | yes | lang-agnostic | **`mit`** | clean |
| **`Matthijs/cmu-arctic-xvectors`** | speaker embeddings (dataset) | yes | EN speakers | **`mit`** | clean |

SpeechT5 detail: `microsoft/speecht5_tts` (`AutoModelForTextToSpectrogram`, arch `speecht5`, LibriTTS = English-only) + vocoder `microsoft/speecht5_hifigan` (`SpeechT5HifiGan`) + speaker conditioning from `Matthijs/cmu-arctic-xvectors` (single config `default`, single split `validation`, **7,931 rows**, columns `filename`(string) + `xvector`(List[float32], **length 512**), ~21.3 MB parquet; 7 CMU ARCTIC speakers bdl/slt/jmk/awb/rms/clb/ksp). Pass a 512-dim x-vector as `speaker_embeddings`. SpeechT5 outputs **16 kHz**. This is the canonical course-demo S2ST back-end (the `course-demos/speech-to-speech-translation` Space uses exactly Whisper + SpeechT5).

**EN fallbacks (permissive):** `hexgrad/Kokoro-82M` (`apache-2.0`, 88M, StyleTTS2-based; HF lang metadata declares `en` — verify a specific voice file before claiming non-EN); `parler-tts/parler-tts-mini-v1` (`apache-2.0`, 877.8M, English-only, prompt-controllable voice).

**For X → other languages (fr/es/de/vi/hi/pt/…): MMS-TTS [FLAG: NON-COMMERCIAL].**

| Exact id | Resolves | Lang | License | Flag |
|---|:--:|---|---|---|
| `facebook/mms-tts-eng` | yes | English | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |
| `facebook/mms-tts-fra` | yes | French | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |
| `facebook/mms-tts-spa` | yes | Spanish | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |
| `facebook/mms-tts-deu` | yes | German | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |
| `facebook/mms-tts-vie` | yes | Vietnamese | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |
| `facebook/mms-tts-hin` | yes | Hindi | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |
| `facebook/mms-tts-por` | yes | Portuguese | `cc-by-nc-4.0` | **[FLAG: NON-COMMERCIAL]** |

MMS-TTS = VITS (`AutoModelForTextToWaveform`/`VitsModel`+`VitsTokenizer`, arch `vits`, ~36.3M params each), ~1,100+ langs via per-language repos `facebook/mms-tts-<iso639-3>`. Character-tokenized, trained on lower-cased/un-punctuated text; non-Roman scripts need the `uroman` perl preprocessor. Output SR is per-model (`model.config.sampling_rate`, typically 16 kHz). **ALL MMS-TTS repos are `cc-by-nc-4.0` → non-commercial — flag clearly.**

**MMS ids that do NOT resolve (do not use):** `facebook/mms-tts-cmn`, `…-cmn-script_simplified`, `…-cmn-script_traditional`, `facebook/mms-tts-zho`, `facebook/mms-tts-yue`, `facebook/mms-tts-jpn`. → MMS has **no per-language repo for Mandarin Chinese or Japanese**; for those targets choose a different TTS engine.

**Net TTS rule:** X→English → MIT SpeechT5 (commercial-safe default). X→other-language → MMS-TTS (`cc-by-nc-4.0`, non-commercial, flagged) or another engine. No permissive multilingual single-model TTS exists in this verified set.

### 3.5 GPU profile table (H100 / A100 / L4 / T4)
Tunes the **MT fine-tune** (ASR/TTS are inference-only). Effective batch held at **32** across all rows via grad-accum so the LR schedule transfers. Auto-detect via `torch.cuda.get_device_name()`; downgrade MT to the distilled-600M class below A100; T4 has no bf16.

| GPU | VRAM | MT size | Precision | per-device train batch | grad-accum | eval batch | gen beams | Notes |
|---|---|---|---|---|---|---|---|---|
| **H100** | 80 GB | 1.3B-class (or 600M / m2m100-418M) | bf16 + tf32 | 32 | 1 | 32 | 5 | headline target; tf32 matmul on |
| **A100** | 40/80 GB | 600M / m2m100-418M | bf16 + tf32 | 16 | 2 | 16 | 5 | eff. batch 32 |
| **L4** | 24 GB | 600M / m2m100-418M | bf16 | 8 | 4 | 8 | 4 | eff. batch 32; gradient_checkpointing if tight |
| **T4** | 16 GB | distilled-600M / m2m100-418M | **fp16** (no bf16) | 4 | 8 | 4 | 4 | eff. batch 32; `fp16=True`, gradient_checkpointing on |

ASR inference VRAM cross-ref (Report C/E): m2m100_418M fits T4 at batch 8–16 (seq 128, fp16); NLLB-600M fits T4 at batch 8 fp16; Whisper-large-v3 best on H100/A100, downgrade to small on T4 (or use faster-whisper INT8 ~3–4 GB); MMS-TTS <2 GB.

---

## 4. The CASCADE + the deterministic AGENT FSM (D1–D5)

Pipeline states: `INGEST → [D1] → ASR → [D2] → MT → [D3] → TTS → [D4] → ASSEMBLE → [D5] → DONE`.
Every decision is a **pure function** of intermediate outputs (no randomness). Each gate emits `accept | flag(needs_review) | abstain | reroute`. Default failure mode is **fail-soft**: never emit garbage audio silently — flag it. Each tool returns a uniform `run() -> dict`, never raises past the orchestrator, and writes to a `ToolTrace` audit (P02 agent pattern).

### D1 — Input routing
- **Modality:** text input → skip ASR, enter at MT. Audio input → ASR path.
- **Source-language detect** (Whisper `detect_language` or langid on a transcript probe): `p(top_lang) < 0.50` → `flag: ambiguous source language`; detected ≠ declared `src_lang` → `flag: language mismatch` (prefer declared).
- **Length:** audio `> 30 s` (Whisper window) OR text `> ~200 tokens` → **segment** with VAD (e.g. Silero) at silences; keep a `segment_id → time-offset` map for D5 stitching. Short → single unit. Reject `< 0.20 s` non-speech blips as empty.

### D2 — ASR quality gate (don't translate garbage), per segment from Whisper decode stats
- `avg_logprob`: `>= -1.0` accept; `-1.5 .. -1.0` → `flag: low-confidence ASR`; `< -1.5` → `abstain` (don't pass to MT).
- `no_speech_prob`: `>= 0.6` → drop segment as silence/noise.
- `compression_ratio` (hallucination/repetition guard): `> 2.4` → `flag: ASR hallucination`.
- Empty/whitespace transcript → `abstain`.

### D3 — Translation verification gate (round-trip back-translation)
MT source→target, then back-translate target→source, compare to original transcript:
- **chrF** (chrF++ on round-trip): `>= 50` accept; `40 .. 50` → `flag: uncertain translation`; `< 40` → `abstain` (or trigger candidate re-rank, §4 LLM brain).
- **Multilingual sentence-embedding cosine** (LaBSE / LASER, original vs round-trip): `>= 0.80` accept; `0.65 .. 0.80` → flag; `< 0.65` → abstain.
- **Length-ratio sanity:** target/source token ratio outside `[0.5, 2.0]` → `flag: length anomaly`.
- **Combine AND-of-flags:** accept only if chrF AND cosine pass.

### D4 — Audio-QA gate (audiobook-style synthesis QA, reuse P05), per segment after TTS
- **Duration ratio** = synth_duration / expected (expected ≈ char_count / ~14–16 chars·s⁻¹): accept `0.7 .. 1.4`; outside → `flag` + optionally **re-synth** once with adjusted rate. Hard fail if `< 0.3` or `> 3.0` (truncated/runaway).
- **Silence ratio:** leading/trailing/internal silence `> 50%` → `flag: dead air / TTS dropout` → re-synth.
- **Clipping:** fraction of samples at `|amp| >= 0.99` `> 1%` → `flag: clipping` → peak-normalize to −1 dBFS + re-synth/re-gain.
- **Non-empty:** RMS energy `< −45 dBFS` → treat as empty synth → re-synth; `abstain` if it fails twice.

### D5 — Assemble / stitch + final confidence
- Concatenate segments in `segment_id` order using D1 offsets; short crossfades / preserve inter-segment pauses; resample all to a uniform output SR (**16 kHz**, matching SpeechT5/MMS/Seamless contract).
- **Final confidence** = weighted product of per-stage scores, e.g. `conf = w1·norm(avg_logprob) · w2·(chrF/100) · w3·duration_health` (weights ~0.3/0.4/0.3).
- Decision: `conf >= 0.7` → **DONE/accept**; `0.4 .. 0.7` → **DONE but needs_review** (surface flagged segments + intermediate text); `< 0.4` → **abstain** (return text translation only, no audio, with reason codes).
- Emit a structured report: per-segment `{transcript, translation, chrF, cosine, duration_ratio, flags}`.

### Optional LLM "brain" (Anthropic) — OFF by default
Config `--use-llm-judge` (default off). When ON, a Claude call may, **bounded**: (a) **pick among MT candidates** at D3 when chrF/cosine borderline (40–50) — given N beam/candidate translations + back-translations, return an index + one-line rationale; (b) write a human QA note for `needs_review` segments; (c) suggest a re-synth speaking-rate hint at D4.
**It may NOT:** change thresholds, override a hard `abstain`, fabricate a translation not in the candidate set, touch audio bytes, or be on the default path. If the API is unavailable/over-budget/disagrees-without-evidence, the **deterministic rule path is authoritative.** The LLM is an advisory re-ranker, not a decision-maker — keeps the agent reproducible.

---

## 5. Baselines + EVALUATION

Three layers (stage-level + full-pipeline), all reproducible via **`sacrebleu`** (BLEU/chrF) + **`jiwer`** (WER).

### 5.1 Metrics
1. **MT stage (text→text — the trained core) — HEADLINE for model promotion:** **BLEU + chrF** (sacreBLEU) of MT output vs reference translation. **chrF is the primary headline** (robust to morphology, language-agnostic). Optionally COMET (`wmt22-comet-da`) if budget allows.
2. **ASR stage:** **WER** (and CER) via `jiwer`: `jiwer.wer(reference_transcript, asr_transcript)`. Lower is better.
3. **Full pipeline (speech→speech) — HEADLINE for the whole system: ASR-BLEU.** Protocol: synthesize target audio with TTS → run a **separate strong ASR** (Whisper-large-v3) on the synthesized target audio → compute **BLEU (sacreBLEU)** of that re-transcribed text vs the reference translation. **Document the caveat:** ASR-BLEU is a known imperfect proxy for true text-BLEU even with strong ASR (arXiv:2210.11835). Optionally add **BLASER 2.0** (text-free, correlates better with human judgment) as a secondary S2ST metric.

### 5.2 Metrics tooling
`sacrebleu` + `evaluate`: `evaluate.load("sacrebleu")` (BLEU, signature-versioned, reproducible) and `evaluate.load("chrf")` (chrF/chrF++ with `word_order=2`). These are `evaluate` metric modules, not Hub model repos — `pip install sacrebleu evaluate jiwer`.

### 5.3 Baselines / results table (the zero-shot vs fine-tuned story)
Report a small table: **{Identity floor, Zero-shot MT, Fine-tuned MT} × {BLEU, chrF, (COMET)}** for MT; **{WER}** for ASR; **{ASR-BLEU}** for the full pipeline.
- **Identity/dictionary floor:** source-copied / word-by-word dictionary "translation" → no-translation floor.
- **Zero-shot MT:** un-fine-tuned MT core (m2m100 / NLLB off-the-shelf). The fine-tuned model **must beat this on chrF/BLEU to justify training.** (Literature reference point: cascaded Whisper-LV3 + NLLB-3.3B ≈ 21.6 avg BLEU over 27 pairs.)
- **Fine-tuned MT:** the promoted checkpoint.

### 5.4 `Seq2SeqTrainer` recipe (the MT core)
- `Seq2SeqTrainingArguments(predict_with_generate=True, generation_max_length=128, generation_num_beams=5, bf16=True, tf32=True, eval_strategy="steps", save_strategy="steps", load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True, save_total_limit=3, learning_rate=2e-5, warmup_ratio=0.05, weight_decay=0.01, num_train_epochs=3, logging_steps=50)`. Set `torch.backends.cuda.matmul.allow_tf32 = True` and `cudnn.allow_tf32 = True` on Ampere+/Hopper.
- `DataCollatorForSeq2Seq(tokenizer, model=model)` (dynamic padding + label shift). Set tokenizer `src_lang`/`tgt_lang` (m2m100/nllb/mbart) or task prefix (t5/mt5); use `text_target=` for labels; pad labels with `-100`.
- `compute_metrics`: decode preds/labels (replace -100), strip, compute sacreBLEU + chrF.
- Decode: `model.generate(..., forced_bos_token_id=<target>, max_length=..., num_beams=4..5)`.
- **Resume-safe (P02 pattern):** `last = get_last_checkpoint(run_dir) if os.path.isdir(run_dir) else None; trainer.train(resume_from_checkpoint=last)`.
- **T4 auto-fallback:** when `torch.cuda.is_bf16_supported()` is False → `bf16=False, fp16=True`, gradient_checkpointing on.

---

## 6. Deployment + Continual Learning

### 6.1 FastAPI surface
All audio I/O goes through ffmpeg/libsndfile; audio responses written to a temp dir, served via a static mount; `target_audio_url` points to the generated WAV.

- **`POST /translate-speech`** — full cascade (`multipart/form-data`): `file` (UploadFile: wav/mp3/m4a/ogg/flac), `source_lang` (optional, autodetect), `target_lang` (required), `return_audio` (bool, default true), `voice`/`speaker` (optional). Pipeline: decode→16 kHz mono (ffmpeg) → Whisper ASR → MT → TTS → encode WAV. Response includes `source_transcript`, `source_lang`, `translation`, `target_lang`, `target_audio_url`, `model_version`, and a `decision_trace` array (per-stage `{stage, ms, model, …}` incl. detected lang, beams, durations).
- **`POST /translate-text`** — text → translation (+ optional audio) (JSON): `{"text", "source_lang", "target_lang", "return_audio"}` → `{"translation", "source_lang", "target_lang", "target_audio_url": null|"…", "model_version", "decision_trace":[…]}`.
- **`POST /transcribe`** — ASR only (multipart): `file`, `language` (optional) → `{"transcript", "language", "segments":[{start,end,text}], "model_version"}`.
- **`GET /healthz`** — `{"status":"ok","asr_loaded":true,"mt_loaded":true,"tts_loaded":true,"device":"cuda"|"cpu","ffmpeg":true,"multipart":true|false}`.
- **`GET /version`** — `{"app_version","model_version":"p13-…-ft@<date>","asr","mt","tts","git_sha"}`.
- **Static:** `GET /audio/{uuid}.wav` (FileResponse / StaticFiles, `media_type="audio/wav"`).

### 6.2 python-multipart lesson (P05, critical)
`python-multipart` is **required** for any `UploadFile`/`Form` route. Probe at startup and **conditionally register** the file-upload routes only when multipart is importable; otherwise expose only the JSON `/translate-text` route and a degraded `/healthz` (`"multipart": false`) so the app still boots in a slim/CPU/test env:
```python
try:
    import multipart  # python-multipart
    HAS_MULTIPART = True
except ImportError:
    HAS_MULTIPART = False
# register /translate-speech, /transcribe only if HAS_MULTIPART
```
**Gotcha:** the `/translate-speech` (and `/transcribe`) routes exist **only when python-multipart is present.**

### 6.3 Gradio demo (`app/`)
`gr.Audio(sources=["microphone","upload"], type="filepath")` → cascade → `gr.Audio(type="filepath", autoplay=True)` for translated audio, plus two `gr.Textbox` (transcript, translation) and a `gr.JSON`/`gr.Dataframe` rendering `decision_trace`. Source/target dropdowns. Calls the same in-process pipeline (or the FastAPI client). Mountable on FastAPI via `gr.mount_gradio_app(app, demo, path="/demo")`.

### 6.4 Audio-deps / multipart / ffmpeg notes
- **System (Dockerfile `apt-get`):** `ffmpeg`, `libsndfile1` (+ `uroman` only if supporting non-Roman MMS-TTS target scripts).
- **Python:** `python-multipart` (uploads), `soundfile` (libsndfile WAV r/w), `librosa`/`torchaudio` (resample to 16 kHz), `pydub` (format conversion via ffmpeg), `faster-whisper` or `openai-whisper`/`transformers` for ASR, `uvicorn[standard]`, `torch`/`transformers`/`datasets`/`accelerate`.
- Always resample input to **16 kHz mono** for Whisper. Write synth output at the model's SR: `soundfile.write(..., samplerate=model.config.sampling_rate)` (SpeechT5 = 16 kHz; MMS-VITS per-model). On Windows install ffmpeg and put it on PATH (non-WAV inputs need it).

### 6.5 Continual learning loop
1. **Collect** new in-domain parallel pairs (domain audio + human/verified target translations + source transcripts).
2. **Fine-tune MT** on accumulated + new parallel text (warm-start from the current promoted checkpoint; same resume-safe `Seq2SeqTrainer` config). ASR/TTS never trained.
3. **Eval / non-regression gate:** run the eval protocol on a held-out test set. **Promote only if** new chrF ≥ old chrF − ε (e.g. ε = 0.2 chrF) AND BLEU non-regressing AND no per-language-pair regression beyond threshold. (ASR/TTS unchanged → WER/ASR-BLEU shifts attributable to MT.)
4. **Promote** → bump `model_version` (e.g. `p13-m2m100-418M-ft@<date>` or `p13-nllb-600M-ft@<date>`), update `/version` + `model_version` in all responses; keep previous version for rollback; log eval deltas to the monitoring module.

---

## 7. Offline / no-torch fallbacks + GOTCHAS

### 7.1 Offline / no-torch fallbacks (so tests/agent/eval run with no audio/torch/network)
Heavy deps (torch/transformers/datasets/librosa/soundfile) imported **lazily inside functions** so the package imports and tests run with only core deps (P02 pattern). Graceful degradation everywhere:
- **Text-input path:** `/translate-text` and the MT/agent/eval pipeline run with no audio and no ASR/TTS — text in, text out (audio optional). This is the primary path that works torch-free if the MT engine has a stub.
- **Dictionary/identity MT** over a **seed `fr→en` phrase-pair table with gold translations** (small bundled list): when torch/transformers is unavailable, MT degrades to word-by-word dictionary lookup or identity copy. Doubles as the §5 identity/dictionary baseline.
- **Stub ASR:** returns a fixed/canned transcript (and a synthetic `avg_logprob`/`no_speech_prob`) so D1/D2 and the FSM run with no audio/torch. Lets the agent and eval exercise gates deterministically.
- **Stub TTS:** returns a tiny silent/synthetic WAV (or just duration metadata) so D4/D5 and `/translate-speech`'s contract are testable with no audio backend.
- **Seed phrase pairs with gold translations** back unit tests for the eval harness (BLEU/chrF compute against gold without any model or network).

### 7.2 GOTCHAS
- **Streaming dataset probes:** CoVoST 2 / CommonVoice custom loaders break the HF Viewer (501); probe configs/columns/sizes via streaming or the parquet mirror (`fixie-ai/covost2`) rather than the official loader.
- **CoVoST / CommonVoice gating & deprecation:** official Mozilla Common Voice HF repos are deprecated/empty (moved off-HF Oct 2025); use the `fixie-ai`/`fsicoli` CC0 mirrors or the self-contained `fixie-ai/covost2`.
- **NC license flags:** **NLLB** (`cc-by-nc-4.0`), **MMS-TTS** (all `cc-by-nc-4.0`), **SeamlessM4T v1/v2** (`cc-by-nc-4.0`), **CoVoST 2 + mirror** (`cc-by-nc-4.0`), **IWSLT2017** (`cc-by-nc-nd-4.0`) are **non-commercial** (IWSLT also no-derivs). OPUS-100/WMT14/KDE4/mBART-50 carry **unknown** licenses. FLORES/FLORES+ are **gated + CC-BY-SA share-alike.** Keep the commercial-clean default stack: **m2m100 (MIT) + Whisper (Apache-2.0) + SpeechT5/HiFi-GAN/cmu-arctic-xvectors (MIT)** for `fr→en`.
- **ASR-BLEU is the right S2ST metric** for the full pipeline (with the documented imperfect-proxy caveat); chrF on MT output is the headline for model promotion.
- **CLI ASCII-only / Windows cp1252:** keep CLI output ASCII-only (no fancy unicode) so it doesn't crash on Windows cp1252 consoles. Logs to **stderr**; stdout stays pipeable JSON.
- **`/translate-speech` route only when python-multipart present** (and `/transcribe`); otherwise only `/translate-text` + degraded `/healthz`.
- **Chinese/Japanese targets:** MMS has no per-language repo (`mms-tts-cmn/zho/yue/jpn` do not resolve) — pick another TTS engine for those targets.

---

## 8. Reuse notes

Replicate the P02 exemplar structure under `D:\NLP Industry Projects\13_Speech_to_Speech_Translation\`:
package `src/s2st/{config.py, cli.py, logging_utils.py, data/, models/, training/, agent/, api/, analysis/, autoreport/, monitoring/, automation/, grading/}` + `configs/*.yaml` + `data/` (download scripts, no large data) + `models/` (gitignored) + `tests/` (CPU-only via graceful fallbacks) + `docs/` (14 md) + `notebooks/` (H100 autopilot ipynb + COLAB_GUIDE.md) + `app/` (gradio) + `deploy/` (HF Space) + `sample_data/` + Dockerfile + docker-compose + Makefile + pyproject.toml + requirements.txt + requirements_colab.txt + `.github/workflows/ci.yml` + README. Conditional-multipart route registration lives in `src/s2st/api/`.

Specifically reuse:
- **P05 (Audiobook Generation):** the TTS invocation + **audio-QA gate** (duration/silence/clipping/RMS checks) → this is D4; and the **python-multipart conditional-route** lesson (§6.2).
- **P10 (Meeting Minutes):** the **Whisper ASR** front-end + segment handling → D1/D2 (segments, `avg_logprob`/`no_speech_prob`/`compression_ratio`).
- **Standard templates:** `config` (dataclasses + YAML, env-var paths, unknown-key tolerant), `logging_utils` (stderr), model `registry`, `autoreport` (PDF + PPTX), `monitoring`, `grading` (checklist), `automation`/`autopilot` (one-button train→eval→benchmark→error-analysis→report.pdf+slides.pptx+grading+zip). Agent = deterministic FSM with uniform `run()->dict` tools + ToolTrace + optional validated LLM brain that falls back to rules.
- **H100 notebook patterns:** Controls cell with `#@param`; GPU auto-profile (H100/A100/L4/T4 → batch+precision, effective batch const at 32); Drive-persisted artifacts + HF cache; resume-safe via `get_last_checkpoint`; Colab-safe install (never reinstall torch; `pip install -e . --no-deps`); built by a Python generator for valid JSON. Reference: `D:\Toxicity Agent Project\Toxicity_Agent_Colab_Training_v12_*.ipynb`.

---

### Appendix — exact ids quick reference (commercial-clean default `fr→en` stack in bold)

- ASR: **`openai/whisper-small`** (apache-2.0) · `openai/whisper-base` · `openai/whisper-large-v3` · `distil-whisper/distil-large-v3` (mit, EN-only)
- MT core: **`facebook/m2m100_418M`** (mit) · `facebook/nllb-200-distilled-600M` (cc-by-nc-4.0 [FLAG]) · `Helsinki-NLP/opus-mt-fr-en` (apache-2.0) · `facebook/mbart-large-50-many-to-many-mmt` (no-tag [FLAG]) · `google/madlad400-3b-mt` (apache-2.0) · `google-t5/t5-small` / `google/mt5-small` (apache-2.0)
- TTS (→en): **`microsoft/speecht5_tts`** + **`microsoft/speecht5_hifigan`** + **`Matthijs/cmu-arctic-xvectors`** (all mit) · `hexgrad/Kokoro-82M` · `parler-tts/parler-tts-mini-v1` (apache-2.0)
- TTS (→other): `facebook/mms-tts-<iso639-3>` (all cc-by-nc-4.0 [FLAG])
- Optional E2E: `facebook/seamless-m4t-v2-large` / `facebook/hf-seamless-m4t-medium` (cc-by-nc-4.0 [FLAG])
- Datasets: **`fixie-ai/covost2`/`fr_en`** (cc-by-nc inherited [FLAG]) · `Helsinki-NLP/opus-100`/`en-fr` (unknown [FLAG]) · `wmt/wmt14`/`fr-en` (unknown [FLAG]) · **`google/fleurs`/`fr_fr`** (cc-by-4.0) · `openlanguagedata/flores_plus` (cc-by-sa-4.0 [FLAG], 🔒 gated) · `google/cvss` (cc-by-4.0)
- Metrics: `sacrebleu` + `evaluate` (BLEU, chrF) · `jiwer` (WER/CER) · optional COMET `wmt22-comet-da`, BLASER 2.0
