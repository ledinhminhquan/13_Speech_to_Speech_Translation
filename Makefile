.PHONY: help install install-all test lint compile data baseline train evaluate tune demo serve dashboard report slides autopilot grade clean

PY ?= python
PYTHONPATH := src

help:
	@echo "s2st — common targets:"
	@echo "  install        core install (no torch)      install-all  everything (.[all])"
	@echo "  test           offline test suite            lint         ruff check"
	@echo "  data           dataset streaming probes       baseline     dictionary MT baseline"
	@echo "  train          fine-tune the MT core          evaluate     chrF/BLEU vs baselines"
	@echo "  tune           decoding (num_beams) search    demo         agent on the seed pairs"
	@echo "  serve          FastAPI (+ --ui)               dashboard    Gradio demo"
	@echo "  report/slides  generate report.pdf/slides.pptx"
	@echo "  autopilot      one-button full pipeline        grade        rubric self-check"

install:
	pip install -e .
install-all:
	pip install -e ".[all]"
test:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m pytest -q
lint:
	ruff check src
compile:
	$(PY) -m compileall -q src/s2st

data:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli data
baseline:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli train-baseline
train:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli train-mt
evaluate:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli evaluate
tune:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli tune
demo:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli demo-agent
serve:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli serve --ui
dashboard:
	PYTHONPATH=$(PYTHONPATH) $(PY) app/gradio_app.py
report:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli generate-report
slides:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli generate-slides
autopilot:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli autopilot
grade:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m s2st.cli grade

clean:
	rm -rf artifacts .pytest_cache .ruff_cache **/__pycache__
