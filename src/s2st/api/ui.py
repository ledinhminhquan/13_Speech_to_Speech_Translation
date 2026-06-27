"""Gradio demo for the speech-to-speech translation cascade (lazy-imported).

A "translate text" tab (type source text -> translation + decision trace) and a
"translate speech" tab (mic/file -> transcript + translation + synthesized audio).
Gradio is imported lazily so the package imports without it.
"""

from __future__ import annotations

from typing import Optional

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _agent(cfg: Optional[AppConfig] = None):
    from ..agent.s2st_agent import S2STAgent
    return S2STAgent(cfg or AppConfig(), load_model=True)


def build_demo(cfg: Optional[AppConfig] = None):
    import gradio as gr
    cfg = cfg or AppConfig()
    agent = _agent(cfg)

    def do_text(text: str):
        if not (text or "").strip():
            return {"error": "enter source text"}, ""
        job = agent.run(text, is_audio=False, synth=False, save=False)
        sd = job.to_dict()
        head = {"translation": sd["translation"], "confidence": sd["confidence"],
                "needs_review": sd["needs_review"], "status": sd["status"],
                "decisions": [(d["id"], d["branch"]) for d in sd["decisions"]]}
        return head, sd["rationale"]

    def do_speech(audio_path: str):
        if not audio_path:
            return {"error": "record or upload audio"}, None, ""
        job = agent.run(audio_path, is_audio=True, synth=True, save=True)
        sd = job.to_dict()
        head = {"transcript": sd["transcript"], "translation": sd["translation"],
                "confidence": sd["confidence"], "needs_review": sd["needs_review"],
                "decisions": [(d["id"], d["branch"]) for d in sd["decisions"]]}
        return head, (sd["audio_path"] or None), sd["rationale"]

    with gr.Blocks(title=cfg.serving.api_title) as demo:
        gr.Markdown(f"# {cfg.serving.api_title}\n"
                    f"Cascade **ASR -> MT -> TTS** ({cfg.mt.src_lang} -> {cfg.mt.tgt_lang}). "
                    "Low-confidence output is flagged for human review.")
        with gr.Tab("Translate text"):
            txt = gr.Textbox(label=f"Source text ({cfg.mt.src_lang})", lines=4)
            btn = gr.Button("Translate", variant="primary")
            out = gr.JSON(label="Result")
            rat = gr.Textbox(label="Rationale")
            btn.click(do_text, txt, [out, rat])
        with gr.Tab("Translate speech"):
            aud = gr.Audio(sources=["microphone", "upload"], type="filepath",
                           label=f"Source audio ({cfg.mt.src_lang})")
            sbtn = gr.Button("Translate speech", variant="primary")
            sout = gr.JSON(label="Result")
            saud = gr.Audio(label=f"Translated audio ({cfg.mt.tgt_lang})")
            srat = gr.Textbox(label="Rationale")
            sbtn.click(do_speech, aud, [sout, saud, srat])
    return demo


def launch(cfg: Optional[AppConfig] = None, host: str = "0.0.0.0", port: int = 7860):
    build_demo(cfg).launch(server_name=host, server_port=port)


__all__ = ["build_demo", "launch"]
