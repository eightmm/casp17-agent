.PHONY: help sync lock test lint fmt typecheck status clean retrospective

PY := /home/jaemin/project/CASP17_own/.venv/bin/python
UV := uv

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

sync:  ## install dependencies including the dev group
	$(UV) sync --group dev

lock:  ## refresh uv.lock
	$(UV) lock

test:  ## run pytest (skip GPU tests on master)
	$(UV) run pytest -m "not gpu"

lint:  ## ruff check
	$(UV) run ruff check src tests

fmt:  ## ruff format + import sort
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

typecheck:  ## mypy
	$(UV) run mypy src

status:  ## CLI status check
	$(UV) run casp17 status

retrospective:  ## run the retrospective regression panel
	$(UV) run python scripts/retrospective_panel.py \
	    --panel data/retrospective/panel.yaml \
	    --lg-root submissions \
	    --json-out runs/retrospective_panel.json

clean:  ## remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
