PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit

.PHONY: smoke test eda curate app clean-cache

smoke:
	$(PYTEST) tests/test_dicom_invariants.py -q

test:
	$(PYTEST) tests/ -q

eda:
	$(PYTHON) -m eda.rsna_lumbar.run_eda

curate:
	$(PYTHON) -m src.preprocess.curate

app:
	$(STREAMLIT) run app/Home.py

clean-cache:
	rm -rf .pytest_cache .ruff_cache
