PYTHON ?= python

.PHONY: install dev-install test lint format demo evaluate app

install:
	$(PYTHON) -m pip install -e .

dev-install:
	$(PYTHON) -m pip install -e '.[dev]'

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts streamlit_app

format:
	$(PYTHON) -m ruff format src tests scripts streamlit_app

demo:
	$(PYTHON) scripts/generate_demo_data.py --output-dir reports/demo --rows 2000
	$(PYTHON) scripts/run_evaluation.py --prediction-dir reports/demo --output-dir reports/demo/evaluation --bootstrap-samples 10 --curve-points 100

evaluate:
	$(PYTHON) scripts/run_evaluation.py --config configs/evaluation.yaml

app:
	$(PYTHON) -m streamlit run streamlit_app/app.py --server.address 0.0.0.0 --server.port 8501
