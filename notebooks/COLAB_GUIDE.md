# Colab Guide — training s2st on an H100 (auto-adapts A100/L4/T4)

Run `S2ST_Colab_Training_H100_AUTOPILOT.ipynb`: upload the repo, set a few controls, **Run all**.

## 0. What gets trained
- **Only the MT core** (the machine-translation stage) is fine-tuned — HF `Seq2SeqTrainer`,
  selected on **chrF**, on `fr->en` transcript->translation pairs.
- **ASR (Whisper) and TTS (SpeechT5) are pretrained/frozen** — downloaded, not trained.
- The notebook also evaluates the fine-tuned MT against the zero-shot / dictionary /
  identity baselines and builds the report/slides.

## 1. Put the repo where Colab can see it (pick ONE)
- **GitHub (recommended):** push this folder to `https://github.com/<you>/s2st`, set
  `GIT_REPO_URL` in cell 0.
- **Drive:** upload `13_Speech_to_Speech_Translation/` to `MyDrive/s2st/s2st` (repo root =
  `.../s2st/s2st`); leave `GIT_REPO_URL` as the placeholder.

```
MyDrive/s2st/
├── s2st/          <- the repo, if using Drive
└── artifacts/     <- created automatically; the MT model + reports persist here
```

## 2. Runtime
`Runtime -> Change runtime type -> GPU`. H100 ideal but optional — cell 7 auto-profiles
batch/precision for **H100/A100/L4/T4** (T4 has no bf16 -> fp16). Effective batch is held
at ~32 via grad-accum so the LR schedule transfers.

## 3. Controls (cell 0)
- `MT_BASE` — the trainable MT core (`facebook/m2m100_418M` MIT default; NLLB-600M is
  stronger but **CC-BY-NC**; `opus-mt-fr-en` is the cheapest).
- `SRC_LANG`/`TGT_LANG` + `ST_CONFIG` (e.g. `fr_en`) — the direction.
- `ASR_MODEL` — Whisper size (`whisper-small` default; `-large-v3` on H100).
- `MAX_TRAIN_SAMPLES`, `EPOCHS` — training budget.
- `HF_TOKEN` — only for gated repos (these are public).

## 4. Run all
The **autopilot** (cell 10) does everything: baseline -> fine-tune MT -> evaluate ->
analysis -> **report.pdf + slides.pptx + grading + submission_bundle.zip**. Resume-safe:
re-run cell 10 after a disconnect (training resumes from the last checkpoint on Drive).

## 5. Read the results (cell 12)
Look for the fine-tuned MT core's **chrF** beating the **zero-shot / dictionary / identity**
baselines (`beats_dictionary` / `beats_identity` true). BLEU is reported alongside.

## 6. Test the trained model (cell 13)
Cell 13 translates a French sentence with the trained MT core. To translate **audio**,
point `--audio` at a `.wav`/`.mp3` in the source language (Whisper transcribes -> MT ->
SpeechT5 synthesizes English; the agent gates quality at each hop).

## 7. Deliverables (cell 14)
`report.pdf`, `slides.pptx`, `submission_bundle.zip` under
`artifacts/submission/submission-<stamp>/` (on Drive).

## Troubleshooting
- **"Set GIT_REPO_URL..."** — neither a repo URL nor a Drive copy was found; do step 1.
- **CoVoST 2 access** — the `fixie-ai/covost2` mirror is self-contained (no separate
  Common Voice mp3s); keep internet on for the first download.
- **bf16 error on T4** — Turing has no bf16; cell 7 falls back to fp16 automatically.
- **OOM** — lower `MAX_TRAIN_SAMPLES`, pick `m2m100_418M` / `opus-mt-fr-en`, or reduce the batch.
- **No audio output** — ensure cell 3 installed ffmpeg + libsndfile; offline it falls back
  to a placeholder waveform.
- **License** — the commercial-clean stack is m2m100 (MIT) + SpeechT5 (MIT) + Whisper
  (Apache); CoVoST 2 / NLLB / MMS / SeamlessM4T are **CC-BY-NC (non-commercial)**.
