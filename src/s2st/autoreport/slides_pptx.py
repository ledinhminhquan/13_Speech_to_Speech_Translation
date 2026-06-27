"""Generate the submission slides.pptx (python-pptx) — ~12 concise visual slides for the
s2st speech-to-speech translation system. Degrades to a Markdown outline if python-pptx
is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger
from . import charts as charts_mod
from .artifact_loader import load_artifacts, model_version, mt_metric, needs_review_rate

logger = get_logger(__name__)


def _slides(cfg: AppConfig, arts: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
    mc = mt_metric(arts, "model", "chrf")
    dc = mt_metric(arts, "dictionary", "chrf")
    mb = mt_metric(arts, "model", "bleu")
    res = (f"MT chrF {mc:.1f} / BLEU {mb:.1f} vs dictionary chrF {dc:.1f}"
           if (mc is not None and dc is not None) else "train + evaluate to populate results")
    nr = needs_review_rate(arts)
    nrl = f"agent flags {nr:.0%} of outputs for human review" if nr is not None else "agent flags low-confidence output for review"
    d = f"{cfg.mt.src_lang} -> {cfg.mt.tgt_lang}"
    return [
        ("Speech-to-Speech Translation",
         [f"{cfg.author} - Student {cfg.student_id}", "NLP in Industry - Final Assignment",
          f"Spoken {cfg.mt.src_lang} in -> spoken {cfg.mt.tgt_lang} out (configurable)",
          "Cascade ASR -> MT (trainable) -> TTS + agent (D1-D5)",
          "Flags low-confidence output for human review. cf. SeamlessM4T"]),
        ("Business Problem & Motivation",
         ["Break the spoken language barrier (travel, media, contact-centre, accessibility)",
          "End-to-end models are opaque + non-commercial; a cascade is debuggable + license-clean",
          "Errors must be attributable (ASR vs MT vs TTS) and gated, not shipped silently",
          "Goal: quality translation + a confidence signal + a human-review flag"]),
        ("Proposed Solution",
         ["Cascade: pretrained Whisper ASR -> TRAINABLE MT core -> pretrained SpeechT5 TTS",
          "The only fine-tuned stage = the MT model (the NLP heart)",
          "Deterministic agent gates each hop (ASR quality, verify, audio QA)",
          "Optional SeamlessM4T end-to-end engine (non-commercial, flagged)"]),
        ("System Architecture",
         ["ingest -> route (D1) -> ASR -> quality gate (D2)",
          "-> MT -> round-trip verify (D3)",
          "-> TTS -> audio-QA gate (D4) -> finalize (D5)",
          "uniform tool contract + full decision/trace audit"]),
        ("Data & Languages",
         ["Speech-translation: fixie-ai/covost2 fr_en - CC-BY-NC (non-commercial flag)",
          "Text MT corpus: Helsinki-NLP/opus-100 en-fr (license unknown)",
          "Eval: google/fleurs (CC-BY-4.0, permissive)",
          f"Default {d}; offline seed = fr->en pairs + dictionary (no audio/torch)"]),
        ("The Trainable MT Core",
         ["Base: facebook/m2m100_418M (MIT, many-to-many) - fine-tuned with Seq2SeqTrainer",
          "Selected on chrF; bf16/tf32; resume-safe; predict_with_generate",
          "Baselines: zero-shot MT (floor to beat) + dictionary + identity",
          "Alt: NLLB-600M (CC-BY-NC, flag) / opus-mt-fr-en (Apache, cheapest)"]),
        ("Agentic AI Component (D1-D5)",
         ["Deterministic FSM + optional LLM brain (OFF by default, rule fallback)",
          "D1 input routing - D2 ASR-quality gate (don't translate garbage)",
          "D3 round-trip back-translation verify - D4 audio-QA gate",
          "D5 final-confidence gate -> needs_review (abstention is a feature)"]),
        ("Evaluation Results",
         [res, nrl,
          "Metrics: chrF (headline) + BLEU + ASR-BLEU (full pipeline) + WER (ASR)",
          "The fine-tuned MT core must beat the zero-shot / dictionary floors"]),
        ("Deployment Overview",
         ["FastAPI /translate-text + /translate-speech + /transcribe + /healthz + /version",
          "Gradio demo (text + mic/file tabs) with the decision trace",
          "Docker + HF Space; lazy deps, numpy/sklearn offline fallback",
          "Audio routes gated on python-multipart; metadata-only request logging"]),
        ("Continual Learning & Monitoring",
         ["Collect domain (transcript, translation) pairs -> re-fine-tune MT -> promote if chrF non-regressing",
          "Monitor chrF/BLEU + the human-review rate + cascade latency",
          "monitor-log: rising needs-review rate / latency regression = drift signal",
          "ASR/TTS are versioned + swapped (not trained)"]),
        ("Ethics, Privacy & Risks",
         ["Translation aid - low-confidence output flagged, never presented as verified",
          "Mistranslation harm -> D3/D5 gates + abstention; per-direction quality reported",
          "Speech is sensitive PII -> local path, metadata-only logging, neutral synthetic voice",
          "License hygiene -> CoVoST2/MMS/Seamless are CC-BY-NC (flag); clean path = MIT/Apache"]),
        ("Key Takeaways & Future Work",
         ["A controllable, license-clean, debuggable cascade with quality gates at every hop",
          "Fine-tuned MT core beats the zero-shot / dictionary baselines on chrF",
          "Future: streaming/low-latency, voice preservation, more directions, ASR-confidence gating",
          "Future: compare against SeamlessM4T end-to-end as an oracle"]),
    ]


def generate_slides(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    arts = load_artifacts(cfg)
    out_path = Path(out_path) if out_path else run_dir() / "report" / "slides.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slides = _slides(cfg, arts)
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except Exception as exc:
        logger.warning("python-pptx unavailable (%s); writing markdown outline", exc)
        md = "\n\n".join(f"## {t}\n" + "\n".join(f"- {b}" for b in bs) for t, bs in slides)
        alt = out_path.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    try:
        chart = charts_mod.quality_chart(arts.get("eval") or {}, run_dir() / "report" / "slide_quality.png")
    except Exception:
        chart = None
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    accent = RGBColor(0x2B, 0x6C, 0xB0)
    for i, (t, bullets) in enumerate(slides):
        slide = prs.slides.add_slide(blank)
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
        bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
        tf = bar.text_frame; tf.text = t
        tf.paragraphs[0].font.size = Pt(28); tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.5),
                                        Inches(8.3 if (i == 7 and chart) else 12), Inches(5.4))
        bt = body.text_frame; bt.word_wrap = True
        for j, bp in enumerate(bullets):
            p = bt.paragraphs[0] if j == 0 else bt.add_paragraph()
            p.text = "•  " + bp; p.font.size = Pt(20); p.space_after = Pt(10)
        if i == 7 and chart:
            slide.shapes.add_picture(str(chart), Inches(8.9), Inches(1.7), width=Inches(4.0))
        foot = slide.shapes.add_textbox(Inches(0.4), Inches(7.0), Inches(12.5), Inches(0.4))
        foot.text_frame.text = f"{title or cfg.project_title} - {author or cfg.author} ({cfg.student_id})"
        foot.text_frame.paragraphs[0].font.size = Pt(9)
    prs.save(str(out_path))
    logger.info("Slides -> %s", out_path)
    return str(out_path)


__all__ = ["generate_slides"]
