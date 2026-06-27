"""Pytest fixtures — force everything offline + a temp artifacts dir.

No network, no torch, no model downloads: the cascade degrades to passthrough ASR +
dictionary MT + placeholder TTS over the built-in seed.
"""

from __future__ import annotations

import os
import tempfile

import pytest

_TMP = tempfile.mkdtemp(prefix="s2st-test-")
os.environ.setdefault("S2ST_ARTIFACTS_DIR", _TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture
def cfg():
    from s2st.config import AppConfig
    c = AppConfig()
    c.data.use_hf = False
    return c
