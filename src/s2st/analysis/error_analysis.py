"""Translation error analysis: where the MT core / cascade slips.

Runs the cascade agent (offline: passthrough ASR + dictionary MT) on the seed pairs,
scores each translation's chrF vs the gold, and buckets them good / medium / poor;
records the worst examples and the needs_review breakdown. The short keys
``good`` / ``medium`` / ``poor`` are what the charts read. Degrades gracefully.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp
from ..training.metrics import chrf

logger = get_logger(__name__)


def error_analysis(cfg: AppConfig = None, limit: Optional[int] = None, save: bool = True) -> Dict:
    cfg = cfg or AppConfig()
    try:
        from ..agent.s2st_agent import S2STAgent
        from ..data.dataset import seed_split
        from ..data import samples
    except Exception as exc:
        logger.warning("error_analysis: imports unavailable (%s)", exc)
        return _stub(str(exc), save)

    try:
        agent = S2STAgent(cfg, load_model=False)
        pairs = samples.pairs()
        if limit:
            pairs = pairs[:limit]
    except Exception as exc:
        logger.warning("error_analysis: could not build agent (%s)", exc)
        return _stub(str(exc), save)

    good = medium = poor = needs_review = 0
    scores: List[float] = []
    examples: List[Dict] = []
    for p in pairs:
        try:
            job = agent.run(p["src"], is_audio=False, synth=False, save=False)
            sd = job.to_dict()
        except Exception:
            continue
        score = chrf([sd["translation"]], [p["tgt"]])
        scores.append(score)
        if sd["needs_review"]:
            needs_review += 1
        if score >= 60:
            good += 1
        elif score >= 35:
            medium += 1
        else:
            poor += 1
            if len(examples) < 10:
                examples.append({"src": p["src"][:80], "hyp": sd["translation"][:80],
                                 "ref": p["tgt"][:80], "chrf": round(score, 2)})

    n = max(1, len(scores))
    result = {
        "n_eval": len(scores),
        "mean_chrf": round(sum(scores) / n, 2) if scores else 0.0,
        "good": good, "medium": medium, "poor": poor,
        "needs_review": needs_review,
        "needs_review_rate": round(needs_review / n, 3),
        "worst_examples": examples,
    }
    if save:
        _save(result)
    logger.info("error analysis: good=%d medium=%d poor=%d needs_review=%d mean_chrf=%.1f",
                good, medium, poor, needs_review, result["mean_chrf"])
    return result


def _stub(error: str, save: bool, **extra) -> Dict:
    result = {"n_eval": 0, "mean_chrf": 0.0, "good": 0, "medium": 0, "poor": 0,
              "needs_review": 0, "needs_review_rate": 0.0, "worst_examples": [], "error": error}
    result.update(extra)
    if save:
        _save(result)
    return result


def _save(result: Dict) -> None:
    try:
        d = run_dir() / "error_analysis"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"errors-{utc_stamp()}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "latest.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.info("error_analysis: could not save (%s)", exc)


__all__ = ["error_analysis"]
