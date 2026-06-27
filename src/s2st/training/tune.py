"""Lightweight decoding-parameter search for the MT core (num_beams) on the seed/eval.

Sweeps a few ``num_beams`` values and reports chrF/BLEU per setting — a cheap, offline
proxy for the kind of generation tuning you would do before deployment. Uses whichever
translator is available (dictionary offline; fine-tuned/pretrained on Colab).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger
from ..data.dataset import load_eval_pairs, seed_split
from ..mt.translator import load_translator
from . import metrics as M

logger = get_logger(__name__)


def tune(cfg: AppConfig, beams: Optional[List[int]] = None, save: bool = True,
         load_model: bool = True) -> Dict:
    beams = beams or [1, 4, 5]
    pairs = load_eval_pairs(cfg, limit=cfg.data.max_eval_samples)
    if len(pairs) <= 2:
        _, pairs = seed_split(cfg.data.seed)
    src = [p.src for p in pairs]
    refs = [p.tgt for p in pairs]

    trials: List[Dict[str, Any]] = []
    for nb in beams:
        cfg.mt.num_beams = nb
        translator = load_translator(cfg.mt, prefer="transformer" if load_model else "dictionary")
        m = M.translation_metrics(translator.translate_batch(src), refs)
        trials.append({"num_beams": nb, "chrf": m["chrf"], "bleu": m["bleu"]})
        if getattr(translator, "name", "") != "transformer":
            break  # the dictionary baseline is beam-invariant; one trial suffices offline

    best = max(trials, key=lambda t: t["chrf"]) if trials else {}
    result = {"trials": trials, "best": best}
    if save:
        out = run_dir() / "tune"
        out.mkdir(parents=True, exist_ok=True)
        (out / "tune.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("tune: best num_beams=%s chrF=%s", best.get("num_beams"), best.get("chrf"))
    return result


__all__ = ["tune"]
