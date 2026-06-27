#!/usr/bin/env bash
# Offline end-to-end demo: baseline -> evaluate -> agent on the seed pairs.
set -e
export PYTHONPATH=src
export S2ST_ARTIFACTS_DIR="${S2ST_ARTIFACTS_DIR:-./artifacts}"
export HF_HUB_OFFLINE=1
python -m s2st.cli train-baseline
python -m s2st.cli evaluate --fast
echo "--- cascade agent on the seed pairs ---"
python -m s2st.cli demo-agent --fast
