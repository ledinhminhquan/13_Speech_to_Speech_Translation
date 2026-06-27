"""Generate the submission report.pdf for the s2st speech-to-speech translation system.

A 10-15 page report covering every Section-I deliverable: problem & business value,
data & languages (with license flags), the cascade + models (ASR/MT/TTS), the trainable
MT core + baselines, the agent (decisions D1-D5), the evaluation (chrF/BLEU vs baselines
+ ASR-BLEU/WER protocol), deployment, continual learning & monitoring, privacy &
robustness, and ethics. Live numbers come from ``run_dir()`` artifacts via
:mod:`artifact_loader`; missing metrics degrade to placeholders. reportlab is
lazy-imported; a Markdown fallback is written if absent.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_now_iso
from . import charts as charts_mod
from .artifact_loader import (base_model, beats_baseline, has_eval, latency, load_artifacts,
                              model_name, model_version, mt_metric, needs_review_rate, summary_stat)

logger = get_logger(__name__)

_SUBTITLE = ("Speech-to-speech translation as a controllable CASCADE: pretrained Whisper "
             "ASR -> a TRAINABLE machine-translation core (fine-tuned m2m100, the NLP heart) "
             "-> pretrained SpeechT5 TTS, orchestrated by a deterministic agent (decisions "
             "D1-D5) with ASR-quality, round-trip-verification, and audio-QA gates. "
             "Low-confidence output is flagged for human review. Default fr->en. "
             "cf. Meta SeamlessM4T (optional end-to-end engine).")

_SECTIONS = [
    ("1. Problem Definition & Business Value", "problem_definition.md"),
    ("2. Data & Languages", "data_description.md"),
    ("3. The Cascade & Models (ASR / MT / TTS)", "architecture.md"),
    ("4. The MT Core & Optimization", "model_selection.md"),
    ("5. Agent Architecture (Decisions D1-D5)", "agent_architecture.md"),
    ("6. Evaluation Protocol & Baselines", "evaluation.md"),
    ("7. Deployment", "deployment.md"),
    ("8. Continual Learning & Monitoring", "continual_learning_monitoring.md"),
    ("9. Data Privacy & Robustness", "privacy_robustness.md"),
    ("10. Ethics & Responsible AI", "ethics_statement.md"),
]


def _builtin_sections(cfg: AppConfig, arts: Dict[str, Any]) -> Dict[str, str]:
    mc = mt_metric(arts, "model", "chrf")
    dc = mt_metric(arts, "dictionary", "chrf")
    mb = mt_metric(arts, "model", "bleu")
    if mc is not None and dc is not None:
        res_line = (f"In the latest eval the MT core reaches chrF **{mc:.1f}** / BLEU "
                    f"**{mb:.1f}** vs the dictionary baseline chrF **{dc:.1f}**"
                    + (f"; the cascade flags **{needs_review_rate(arts):.0%}** of outputs for review."
                       if needs_review_rate(arts) is not None else "."))
    else:
        res_line = "Run `s2st evaluate` to populate the live numbers here."
    return {
        "problem_definition.md": f"""
## What it does
Given **spoken input** in one language, produce **spoken output** in another:
source audio -> (ASR) source transcript -> (MT) target text -> (TTS) target audio.
Default direction **{cfg.mt.src_lang} -> {cfg.mt.tgt_lang}** (configurable). The system is
a **cascade** of three independent stages so each is inspectable and swappable, and a
deterministic agent gates quality at every hop. Low-confidence output is **flagged for
human review** rather than shipped silently.

## The job-to-be-done
- **Traveller / accessibility** - "speak to me in my language."
- **Media / localization** - "dub this clip into English, but let a human check the doubtful bits."
- **Contact-centre** - "translate the caller in real time, with a confidence signal."
- **Researcher** - "a reproducible, license-clean S2ST baseline I can fine-tune."

## Why a cascade (and why NLP is the core)
The only **trainable NLP component** is the **machine-translation** stage; ASR and TTS
are strong pretrained models. The cascade is error-attributable (know whether a failure
is ASR, MT, or TTS), exploits abundant single-task data, and is easy to keep
license-clean. End-to-end models (SeamlessM4T) win on latency/voice-preservation but are
opaque and non-commercial; we support Seamless as an optional engine, not the default.

## Success metrics
- **Business:** human-review rate (the post-edit load), turnaround time, and the share of
  outputs a human accepts unedited.
- **Technical:** **chrF (headline) + BLEU** on the MT output; **ASR-BLEU** for the full
  speech->speech pipeline; **WER** for the ASR stage; cascade latency.
{res_line}
""",
        "data_description.md": f"""
## Speech-translation data (what trains/evaluates the cascade)
- **`fixie-ai/covost2`** config **`{cfg.data.st_config}`** - the primary speech-translation
  corpus (audio + source `sentence` + target `translation`), a self-contained mirror.
  **License flag: CC-BY-NC-4.0 - NON-COMMERCIAL** (the translation labels; the underlying
  Common Voice audio is CC0). Flagged research-only.
- **`google/fleurs`** (`fr_fr`) - parallel speech eval. **CC-BY-4.0 - permissive, ungated.**

## Text MT corpus (to fine-tune the MT core without audio)
- **`Helsinki-NLP/opus-100`** config **`{cfg.data.mt_config}`** (`translation` struct
  `{{en, fr}}`). **License flag: unknown.** Permissive-at-scale alt: WMT14 (license unknown).

## Languages & direction
Default **{cfg.mt.src_lang} -> {cfg.mt.tgt_lang}**. For X -> English the TTS is the MIT
SpeechT5 (commercial-safe); non-English targets require MMS-TTS (CC-BY-NC, flagged).

## Offline seed
A small set of original fr->en sentence pairs + a compact fr->en dictionary
(`data/samples.py`) so the dictionary MT baseline, the agent (text path), and the metrics
run with **no network, no audio, no GPU**. On Colab the real CoVoST 2 / OPUS / FLEURS replace it.
""",
        "architecture.md": f"""
## The cascade
`INGEST -> [D1] -> ASR -> [D2] -> MT -> [D3] -> TTS -> [D4] -> ASSEMBLE -> [D5]`.
Each stage is a swappable module behind a uniform interface; the agent (Section 5) gates
quality between hops. Heavy deps are lazy so the package imports on numpy/sklearn alone.

## ASR (pretrained, frozen)
`{cfg.asr.model}` (Whisper, Apache-2.0, multilingual) transcribes the source audio and
exposes a confidence signal (avg-logprob / no-speech-prob in production; a transcript
heuristic offline) for the D2 quality gate. Offline / text input: a **passthrough** that
accepts a transcript directly, so the cascade runs with no audio.

## MT (the trainable core - Section 4)
`{base_model(arts)}` (default `facebook/m2m100_418M`, MIT, many-to-many) fine-tuned on the
transcript->translation pairs. Offline fallback: a word-lookup **dictionary** translator.

## TTS (pretrained, frozen)
SpeechT5 (`{cfg.tts.speecht5_model}` + HiFi-GAN + a cmu-arctic x-vector, all MIT) for English
output; MMS-TTS (CC-BY-NC, flagged) for other targets. Offline fallback: a deterministic
**placeholder** waveform so a valid WAV is always produced. Audio is written as 16 kHz mono WAV.
""",
        "model_selection.md": f"""
## The trainable MT core
A **transformer seq2seq translator** is the NLP heart of the cascade.
- **Base:** `{base_model(arts)}` (default `facebook/m2m100_418M`, MIT, ~484M, true
  many-to-many; `src_lang`/`forced_bos_token_id` control). Alternatives: `nllb-200-distilled-600M`
  (CC-BY-NC, flag), `mbart-large-50-many-to-many-mmt`, single-pair `Helsinki-NLP/opus-mt-fr-en`
  (Apache, 75M, cheapest).
- **Baselines:** the **zero-shot** un-fine-tuned model (the floor the fine-tune must beat),
  a **dictionary** word-lookup (offline floor), and an **identity** copy-source floor.

## Optimization
HF `Seq2SeqTrainer`, {cfg.mt.num_train_epochs} epochs, lr {cfg.mt.learning_rate:g}, batch
{cfg.mt.per_device_train_batch_size}, label smoothing {cfg.mt.label_smoothing}, `predict_with_generate`
({cfg.mt.num_beams} beams), bf16+tf32 on Ampere+ / fp16 on T4; selected on **chrF**. The
effective batch is held at ~32 across GPU tiers via grad-accum so the LR schedule transfers.
ASR + TTS are **not** trained.
{res_line}
""",
        "agent_architecture.md": f"""
## FSM
A deterministic finite-state machine; every tool returns a uniform dict and every
transition is logged to a trace. States: `route -> transcribe -> translate -> verify ->
synthesize -> finalize`. An optional LLM **brain** (`{cfg.agent.llm_model}`, OFF by default)
may only annotate a quality note; rules win and the agent runs with **zero paid API calls**.

## Five decisions (each acts on a stage's own output)
- **D1 - input routing.** Audio vs text (text skips ASR); a long input (> {cfg.agent.long_char_threshold}
  chars) is segmented and translated sentence-wise.
- **D2 - ASR-quality gate.** Transcript confidence below {cfg.agent.asr_min_confidence} -> needs_review
  (don't translate garbage); an empty transcript fails fast.
- **D3 - translation-verification gate.** Round-trip back-translation chrF below
  {cfg.agent.verify_min_chrf} -> flag low-confidence (skipped when no reverse translator).
- **D4 - audio-QA gate.** Synthesized seconds-per-character outside
  [{cfg.agent.audio_min_sec_per_char}, {cfg.agent.audio_max_sec_per_char}] -> flag/re-synth
  (catches truncated or runaway synthesis).
- **D5 - final-confidence gate.** Combine the stage signals; below {cfg.agent.min_final_confidence}
  -> needs_review. Abstention/flagging is a feature, not a failure.

The agent emits `{{transcript, translation, back_translation, verify_score, audio_path,
confidence, needs_review, decisions[], trace[]}}` with a full audit trail.
""",
        "evaluation.md": f"""
## Protocol
Evaluate the **MT core** directly (text chrF/BLEU on held-out pairs) and the **full
pipeline** with **ASR-BLEU** (synthesize the target audio, re-run ASR on it, BLEU vs the
reference translation) + **WER** for the ASR stage.

## Metrics
- **chrF (headline)** + **BLEU** for translation quality (via sacrebleu; pure-python
  fallback offline). chrF is the headline - robust to tokenization on small eval sets.
- **ASR-BLEU** for the end-to-end speech->speech path; **WER** for ASR.
- Cascade **latency** (p50/p95) + the agent **needs-review rate**.

## Baselines
- **Zero-shot MT** (un-fine-tuned core) - the floor the fine-tune must beat.
- **Dictionary** word-lookup + **identity** copy-source - the no-translation floors.

{res_line} The fine-tuned MT core must clear the zero-shot / dictionary baselines on chrF -
the central claim of this project.
""",
        "deployment.md": f"""
## Serving
A FastAPI process (`{cfg.serving.api_title}`, {cfg.serving.api_version}). Heavy deps are
lazy-imported so it answers in degraded mode (passthrough ASR + dictionary MT + placeholder
TTS) without GPU libraries.

## Endpoints
- `POST /translate-text` - `{{text, synth?}}` -> translation (+ optional audio).
- `POST /translate-speech` - audio upload -> transcript + translation + target audio
  (registered only when `python-multipart` is present).
- `POST /transcribe` - audio -> transcript. `GET /healthz` / `GET /version`.

## UI / packaging
A Gradio demo (translate-text + translate-speech mic/file tabs) showing the decision trace.
CLI `s2st translate / evaluate / serve`. Multi-stage Docker (CPU default; needs
ffmpeg+libsndfile for real audio) + an HF Space. Requests are logged (metadata only) to
`{cfg.serving.request_log_subdir}/requests.jsonl`.
""",
        "continual_learning_monitoring.md": """
## Continual learning
- **MT refresh:** collect freshly labelled (transcript, translation) pairs for the target
  domain, re-fine-tune the MT core (resume-safe), and promote only if held-out chrF is
  non-regressing -> a new `model_version`.
- **ASR/TTS:** pretrained and versioned; swapped (not trained) when a better model appears.

## Monitoring
- **Quality:** chrF/BLEU on a rolling eval slice + the human-review rate (the post-edit load).
- **Operational:** p50/p95 cascade latency, ASR-source mix (audio vs text), throughput.
- **Drift:** a rising needs-review rate or latency regression vs an earlier window flags
  harder traffic / a degrading model (the `monitor-log` report). Logs are metadata-only.
""",
        "privacy_robustness.md": """
## Data privacy
- **Speech is sensitive** (voiceprints, names, content). The core path is local / no-network;
  the optional LLM brain is opt-in, OFF by default. Request logs store metadata, not raw
  audio or transcripts; uploaded audio is processed transiently.
- **License hygiene:** CoVoST 2 / MMS-TTS / SeamlessM4T are **CC-BY-NC (non-commercial)** and
  flagged; the commercial-clean path is m2m100 (MIT) + SpeechT5 (MIT) + Whisper (Apache) +
  the seed/OPUS text.

## Robustness
- **Error propagation:** an ASR error feeds MT - the D2 gate stops garbage early, and D3's
  round-trip check catches downstream mistranslations.
- **Hallucinated/runaway audio:** the D4 audio-QA gate flags synthesis that is too short/long.
- **Graceful degradation:** every heavy stage has a fallback (passthrough ASR, dictionary MT,
  placeholder TTS), so the service answers even without torch / audio / a network.
- **Abstention:** low-confidence output is flagged for human review, never presented as final.
""",
        "ethics_statement.md": """
## Intended use & dual-use
The system is a **translation aid**: it produces a translation + a confidence signal for a
human to review and act on. Treating low-confidence machine output as authoritative would be
a misuse - the human-review flag exists for exactly that reason.

## Key risks & mitigations
- **Mistranslation harm** (medical/legal/safety contexts) -> the D3 verification + D5
  confidence gates flag doubtful output; abstention is a feature.
- **Bias & fairness** -> MT quality varies by language, dialect, gender, and accent; we report
  per-direction numbers and avoid over-claiming on under-resourced languages.
- **Voice / consent** -> synthesized speech uses a neutral pretrained voice, not a clone of the
  speaker; raw audio is not retained.
- **License misuse** -> CoVoST 2 / MMS-TTS / SeamlessM4T are non-commercial and flagged; the
  redistributable path is MIT/Apache.

The default configuration is offline-capable, flags low-confidence output, attaches a decision
trace to every result, and **never presents unreviewed machine output as a verified translation.**
""",
    }


def _esc(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    s = s.replace("&", "&amp;").replace("<b>", "\x00b\x00").replace("</b>", "\x00/b\x00")
    s = s.replace("<font face='Courier'>", "\x00f\x00").replace("</font>", "\x00/f\x00")
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    s = (s.replace("\x00b\x00", "<b>").replace("\x00/b\x00", "</b>")
          .replace("\x00f\x00", "<font face='Courier'>").replace("\x00/f\x00", "</font>"))
    return s


def _md_to_flowables(md: str, styles, max_lines: int = 280):
    from reportlab.platypus import Paragraph, Preformatted, Spacer
    flow, lines, in_code, code, bullet = [], md.splitlines()[:max_lines], False, [], []

    def flush():
        nonlocal bullet
        for b in bullet:
            flow.append(Paragraph("• " + _esc(b), styles["Body"]))
        bullet = []

    for ln in lines:
        if ln.strip().startswith("```"):
            if in_code:
                flow.append(Preformatted("\n".join(code), styles["Code"])); code = []
            in_code = not in_code
            continue
        if in_code:
            code.append(ln); continue
        s = ln.rstrip()
        if not s:
            flush(); flow.append(Spacer(1, 5)); continue
        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            flow.append(Paragraph(_esc(s.lstrip("#").strip()), styles["H2" if level <= 2 else "H3"]))
        elif s.lstrip().startswith(("- ", "* ")):
            bullet.append(s.lstrip()[2:])
        else:
            flush(); flow.append(Paragraph(_esc(s), styles["Body"]))
    flush()
    return flow


def _results_tables(arts: Dict[str, Any], styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    flow = [Paragraph("Results - MT quality (held-out pairs)", styles["H3"])]
    rows = [["Metric", "identity floor", "dictionary", "model"]]
    if has_eval(arts):
        for key, label in [("chrf", "chrF ^"), ("bleu", "BLEU ^")]:
            iv = mt_metric(arts, "identity", key)
            dv = mt_metric(arts, "dictionary", key)
            mv = mt_metric(arts, "model", key)
            rows.append([label, f"{iv:.1f}" if iv is not None else "-",
                         f"{dv:.1f}" if dv is not None else "-",
                         f"{mv:.1f}" if mv is not None else "-"])
    else:
        rows.append(["run `evaluate`", "-", "-", "-"])
    t = Table(rows, hAlign="LEFT", colWidths=[120, 100, 100, 100])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]))
    flow += [t, Spacer(1, 6),
             Paragraph(f"MT model: <b>{model_name(arts)}</b> (base {base_model(arts)})"
                       + ("  (beats dictionary)" if beats_baseline(arts) else ""), styles["Body"]),
             Spacer(1, 8)]

    nr = needs_review_rate(arts)
    lat = latency(arts, "p50")
    bits = []
    if nr is not None:
        bits.append(f"agent needs-review rate {nr:.0%}")
    if lat is not None:
        bits.append(f"cascade latency p50 ~ {lat:.0f} ms (p95 ~ {latency(arts, 'p95') or 0:.0f} ms)")
    if bits:
        flow.append(Paragraph("; ".join(bits) + ".", styles["Body"]))
    flow.append(Spacer(1, 8))
    return flow


def generate_report(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    title = title or cfg.project_title
    author = author or cfg.author
    arts = load_artifacts(cfg)
    out = Path(out_path) if out_path else run_dir() / "report" / "report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    builtins = _builtin_sections(cfg, arts)

    def section_md(fname: str) -> str:
        doc = read_doc(fname)
        if doc.strip():
            lines = doc.splitlines()
            return "\n".join(lines[:42]) if len(lines) > 42 else doc
        return builtins.get(fname, "")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer)
    except Exception as exc:
        logger.warning("reportlab unavailable (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("T", parent=base["Title"], fontSize=22, leading=26),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], textColor="#1a365d", spaceBefore=10),
        "H3": ParagraphStyle("H3", parent=base["Heading3"], textColor="#2b6cb0"),
        "Body": ParagraphStyle("B", parent=base["BodyText"], fontSize=9.5, leading=13),
        "Code": ParagraphStyle("C", parent=base["Code"], fontSize=7.5, leading=9, backColor="#f4f6f8"),
        "Meta": ParagraphStyle("M", parent=base["BodyText"], fontSize=11, leading=15),
    }
    try:
        built = dict(charts_mod.build_all(arts, out.parent / "charts"))
    except Exception as exc:
        logger.info("charts skipped (%s)", exc)
        built = {}

    story: List[Any] = [
        Spacer(1, 5 * cm), Paragraph(title, styles["Title"]), Spacer(1, 1 * cm),
        Paragraph(f"<b>{author}</b> - Student {cfg.student_id}", styles["Meta"]),
        Paragraph("NLP in Industry - Final Assignment (P13)", styles["Meta"]),
        Paragraph(_SUBTITLE, styles["Meta"]),
        Paragraph(f"Generated {utc_now_iso()}", styles["Body"]),
        Paragraph(f"MT core: <b>{model_version(arts)}</b> (base {base_model(arts)}); "
                  f"ASR {cfg.asr.model}; TTS SpeechT5", styles["Body"]),
    ]
    story.append(PageBreak())
    story += _results_tables(arts, styles)
    for name in ("quality", "buckets"):
        if name in built:
            story += [Image(str(built[name]), width=13 * cm, height=7.0 * cm), Spacer(1, 6)]
    story.append(PageBreak())

    for heading, fname in _SECTIONS:
        story.append(Paragraph(heading, styles["H2"]))
        story += _md_to_flowables(section_md(fname), styles)
        story.append(Spacer(1, 10))

    try:
        SimpleDocTemplate(str(out), pagesize=A4, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                          leftMargin=1.8 * cm, rightMargin=1.8 * cm, title=title, author=author).build(story)
    except Exception as exc:
        logger.warning("reportlab build failed (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)
    logger.info("Report -> %s", out)
    return str(out)


# imported here to keep the top tidy
from .artifact_loader import read_doc  # noqa: E402

__all__ = ["generate_report"]
