#!/usr/bin/env bash
# Start the FastAPI service + Gradio demo (/ui).
set -e
export PYTHONPATH=src
export S2ST_ARTIFACTS_DIR="${S2ST_ARTIFACTS_DIR:-./artifacts}"
python -m s2st.cli --config configs/infer.yaml serve --ui --host 0.0.0.0 --port 8000
