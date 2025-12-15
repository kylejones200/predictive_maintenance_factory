PYTHON ?= python
VENV ?= venv

.PHONY: venv install check draft docs clean

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(VENV)/bin/pip install -e ".[coxph,pycox,ordinal,sequence,docs]"

check:
	$(PYTHON) manuscript/checks/check_structure.py

docs:
	sphinx-build -b html docs docs/_build/html

clean:
	rm -rf manuscript/outputs/*


