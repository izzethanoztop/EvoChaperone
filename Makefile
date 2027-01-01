PY ?= python
PYTEST ?= pytest
STREAMLIT ?= streamlit

.PHONY: test test_local lint cli_smoke ui

test:
	$(PYTEST) tests -q

test_local:
	$(PYTEST) tests -m local_data -q

lint:
	$(PY) -m ruff check src app tests examples

cli_smoke:
	$(PY) -m evochaperone.cli --help
	$(PY) -m evochaperone.cli --version
	$(PY) -m evochaperone.cli query --gene TP53
	$(PY) -m evochaperone.cli analyze-structure --pdb examples/TTR_1F41_dimer.pdb --ranker geometric
	$(PY) -m evochaperone.cli benchmark-summary

ui:
	$(STREAMLIT) run app/streamlit_app.py
