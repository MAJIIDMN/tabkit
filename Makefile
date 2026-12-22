# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
DATA ?= data/toy/transactions.csv
CONFIG ?= configs/toy.yaml
BASELINE ?= configs/baseline.yaml
BENCH ?= configs/bench.yaml

.PHONY: setup hooks test lint format data train eval bench stages clean

setup:            ## core + dev tools; enough for tests and the offline demo
	uv sync

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format:
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

data: $(DATA)     ## generate the seeded toy transactions CSV

$(DATA):
	$(RUN) tabkit data make-toy --out $(DATA)

train: $(DATA)    ## fit CONFIG and write runs/<name>/
	$(RUN) tabkit train -c $(CONFIG)

eval: $(DATA)     ## compare the logistic baseline with CONFIG on the temporal holdout
	$(RUN) tabkit eval -c $(BASELINE) -c $(CONFIG)

bench: $(DATA)    ## rank the BENCH candidates over rolling-origin folds
	$(RUN) tabkit bench -c $(BENCH)

stages:
	$(RUN) tabkit stages

clean:            ## remove run outputs and generated data
	rm -rf runs data/toy
