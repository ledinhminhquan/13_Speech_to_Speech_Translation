"""Offline evaluate() + grading checklist + monitoring-report smoke tests."""

from __future__ import annotations

from pathlib import Path

from s2st.training.evaluate import evaluate
from s2st.monitoring.drift_report import monitoring_report
from s2st.grading.checklist import build_checklist


def test_evaluate_offline(cfg):
    res = evaluate(cfg, save=False, load_model=False)
    assert res["model"]["chrf"] is not None and res["model"]["bleu"] is not None
    # the dictionary model beats the identity copy-source floor on chrF
    assert res["summary"]["beats_identity"] is True


def test_monitoring_report_no_data(cfg):
    rep = monitoring_report(cfg, log_path="/nonexistent/path.jsonl", save=False)
    assert rep["status"] == "no_data"


def test_grade_runs():
    repo = Path(__file__).resolve().parents[1]
    res = build_checklist(repo)
    assert "summary" in res and res["summary"]["total"] > 0
    assert res["summary"]["FAIL"] == 0   # full repo -> no FAILs
