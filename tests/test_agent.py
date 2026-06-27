"""The cascade agent runs offline: text path, all D1-D5, gates, ASR passthrough."""

from __future__ import annotations

from s2st.agent.s2st_agent import S2STAgent
from s2st.agent import policy
from s2st.config import AppConfig


def _agent(cfg):
    return S2STAgent(cfg, load_model=False)


def test_agent_offline_stack(cfg):
    agent = _agent(cfg)
    assert agent.translator.name == "dictionary"
    assert agent.back_translator is None       # no reverse translator offline -> D3 skips


def test_agent_text_translation_all_decisions(cfg):
    agent = _agent(cfg)
    job = agent.run("Le president a signe un nouvel accord commercial.",
                    is_audio=False, synth=False, save=False)
    sd = job.to_dict()
    assert sd["status"] in ("completed", "needs_review")
    assert sd["translation"] and "president" in sd["translation"].lower()
    assert {d["id"] for d in sd["decisions"]} >= {"D1", "D2", "D3", "D4", "D5"}
    assert all(t["ok"] for t in sd["trace"])
    assert sd["asr_source"] == "passthrough"


def test_empty_input_fails(cfg):
    agent = _agent(cfg)
    job = agent.run("", is_audio=False, synth=False, save=False)
    assert job.status.value == "failed"


def test_long_input_segments(cfg):
    agent = _agent(cfg)
    long_text = "Bonjour le monde. " * 40   # > long_char_threshold
    job = agent.run(long_text, is_audio=False, synth=False, save=False)
    sd = job.to_dict()
    assert sd["segmented"] is True and sd["n_segments"] > 1
    assert any(d["id"] == "D1" and "segment" in d["branch"] for d in sd["decisions"])


def test_translate_text_helper(cfg):
    agent = _agent(cfg)
    r = agent.translate_text("Bonjour, comment allez-vous aujourd'hui ?")
    assert "translation" in r and r["translation"]
    assert 0.0 <= (r["confidence"] or 0.0) <= 1.0


def test_policy_gates():
    ac = AppConfig().agent
    # D1
    assert policy.route_input("x" * 500, False, ac)["segment"] is True
    assert policy.route_input("short", False, ac)["segment"] is False
    # D2
    assert policy.asr_quality_gate(0.9, "a real transcript", ac)["ok"] is True
    assert policy.asr_quality_gate(0.1, "x", ac)["ok"] is False
    assert policy.asr_quality_gate(0.9, "", ac)["fail"] is True
    # D3 (skipped when None)
    assert policy.verify_gate(None, ac)["branch"] == "skipped"
    assert policy.verify_gate(0.1, ac)["ok"] is False
    # D4
    assert policy.audio_qa_gate("hello world", 1.0, ac)["ok"] is True
    assert policy.audio_qa_gate("hello world", 0.01, ac)["ok"] is False   # too short
    # D5
    g = policy.final_gate(0.9, True, True, ac)
    assert g["needs_review"] is False
    g2 = policy.final_gate(0.2, False, True, ac)
    assert g2["needs_review"] is True
