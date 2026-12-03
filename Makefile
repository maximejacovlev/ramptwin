PY ?= ../.venv/bin/python

all:            ## regenerate everything (data, figures, CAD, docs, report)
	$(PY) run_all.py

test:           ## closed-form checks of the mechanics
	$(PY) -m pytest -q tests

report:         ## rebuild only the report and RESULTS.md from data/results.json
	$(PY) scripts/13_report.py

clean-data:     ## delete simulation results (forces a full recomputation)
	rm -f data/*.csv data/*.json data/*.joblib

.PHONY: all test report clean-data
