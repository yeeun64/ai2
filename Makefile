PYTHON ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: validate test
validate:
	$(PYTHON) -m museum_relations validate

test:
	$(PYTHON) -m unittest discover -s tests -v

.PHONY: replay
replay:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -B scripts/replay_public.py reproduction
