"""Evaluate the MT core (chrF/BLEU) vs baselines + run the cascade agent on the seed.

The MT model (fine-tuned transformer when present, else the dictionary baseline) is
scored against (a) an **identity / copy-source** floor and (b) the **dictionary**
baseline, on held-out pairs (CoVoST 2 / OPUS test on Colab; the seed offline). chrF is
the headline. The agent is then run on a few seed sources to confirm the full cascade
(D1-D5) produces a translation + a confidence. WER (ASR) is reported only when audio +
references are available (Colab); offline it is omitted.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp
from ..data.dataset import load_eval_pairs, seed_split
from ..mt.translator import DictionaryTranslator, load_translator
from . import metrics as M

logger = get_logger(__name__)


class _Identity:
    name = "identity"
    version = "id-1.0"

    def translate(self, text: str) -> str:
        return text

    def translate_batch(self, texts):
        return list(texts)


def evaluate(cfg: AppConfig, limit: Optional[int] = None, save: bool = True,
            load_model: bool = True) -> Dict:
    pairs = load_eval_pairs(cfg, limit=limit or cfg.data.max_eval_samples)
    if len(pairs) <= 2:
        _, pairs = seed_split(cfg.data.seed)
    src = [p.src for p in pairs]
    refs = [p.tgt for p in pairs]

    model = load_translator(cfg.mt, prefer="transformer" if load_model else "dictionary")
    dictionary = DictionaryTranslator()
    identity = _Identity()

    result: Dict = {"n_eval": len(pairs), "pair": f"{cfg.mt.src_lang}-{cfg.mt.tgt_lang}"}
    result["model_name"] = getattr(model, "name", "?")
    result["model"] = M.translation_metrics(model.translate_batch(src), refs)
    result["dictionary"] = M.translation_metrics(dictionary.translate_batch(src), refs)
    result["identity"] = M.translation_metrics(identity.translate_batch(src), refs)

    # ---- agent end-to-end on a few seed sources (text path) ----
    try:
        from ..agent.s2st_agent import S2STAgent
        agent = S2STAgent(cfg, load_model=load_model, translator=model)
        demos = []
        for p in pairs[:5]:
            job = agent.run(p.src, is_audio=False, synth=False, save=False)
            demos.append({"src": p.src[:60], "translation": job.translation[:80],
                          "needs_review": job.needs_review, "confidence": job.confidence})
        result["agent_demos"] = demos
        result["agent_needs_review_rate"] = round(sum(d["needs_review"] for d in demos) / max(1, len(demos)), 3)
    except Exception as exc:
        logger.info("agent demo skipped (%s)", exc)
        result["agent_demos"] = []

    m, b, idn = result["model"], result["dictionary"], result["identity"]
    result["summary"] = {
        "model_name": result["model_name"],
        "model_chrf": m["chrf"], "model_bleu": m["bleu"],
        "dictionary_chrf": b["chrf"], "identity_chrf": idn["chrf"],
        "beats_identity": m["chrf"] >= idn["chrf"],
        "beats_dictionary": m["chrf"] >= b["chrf"],
    }
    if save:
        out = run_dir() / "eval"
        out.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(result, indent=2, ensure_ascii=False)
        (out / f"eval-{utc_stamp()}.json").write_text(payload, encoding="utf-8")
        (out / "latest.json").write_text(payload, encoding="utf-8")
        logger.info("Eval: %s chrF=%s BLEU=%s vs dict chrF=%s vs identity chrF=%s",
                    result["model_name"], m["chrf"], m["bleu"], b["chrf"], idn["chrf"])
    return result


__all__ = ["evaluate"]
