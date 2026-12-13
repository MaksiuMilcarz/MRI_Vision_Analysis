PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit

.PHONY: smoke test lint eda curate cases cache cache-v2 colab-code baseline0 app clean-cache

smoke:
	$(PYTEST) tests/test_dicom_invariants.py -q

test:
	$(PYTEST) tests/ -q

lint:
	.venv/bin/ruff check src eda app tests

eda:
	$(PYTHON) -m eda.rsna_lumbar.run_eda

curate:
	$(PYTHON) -m src.preprocess.curate

cases:
	$(PYTHON) -m src.preprocess.case_studies

cache:
	$(PYTHON) -m src.ml.build_cache

cache-v2:
	$(PYTHON) -m src.ml.build_cache_v2

colab-code:
	$(PYTHON) -m src.ml.build_cache --code-zip-only

baseline0:
	$(PYTHON) -m src.ml.trainer --baseline0

app:
	PYTHONPATH=. $(STREAMLIT) run app/Home.py

clean-cache:
	rm -rf .pytest_cache .ruff_cache
