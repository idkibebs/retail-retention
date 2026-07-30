# Convenience targets. On Windows without `make`, run the python commands directly
# (see the README "Quickstart"); each target is a one-liner.

.PHONY: install test data pipeline notebook report clean

install:        ## install the package + dev extras
	pip install -e ".[dev]"

test:           ## run the test suite
	pytest -q

pipeline:       ## run the full pipeline (real data if reachable, else synthetic)
	python scripts/run_all.py --source auto

synthetic:      ## run the full pipeline on synthetic data (offline, deterministic)
	python scripts/run_all.py --source synthetic

notebook:       ## regenerate & execute the walkthrough notebook
	python notebooks/build_notebook.py

clean:          ## remove generated data artifacts (keeps committed figures)
	rm -rf data/raw/* data/processed/*
