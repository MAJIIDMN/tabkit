# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
DATA ?= data/toy/transactions.csv
CONFIG ?= configs/toy.yaml
BASELINE ?= configs/baseline.yaml
BENCH ?= configs/bench.yaml
LATER ?= data/toy/later.csv
MODEL ?= runs/toy-hgb
PORT ?= 8000

.PHONY: setup hooks test lint format data train eval bench drift serve stages clean

setup:            ## core + dev tools + the api extra; enough for tests and the offline demo
	uv sync --extra api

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

$(LATER):
	$(RUN) tabkit data make-toy --out $(LATER) --rows 5000 --days 45 --start 2024-07-01 --seed 1 --fraud-rate 0.03

drift: $(DATA) $(LATER)  ## PSI per column between the toy set and a later batch with twice the fraud
	$(RUN) tabkit drift $(DATA) $(LATER)

serve:            ## POST /score for MODEL on 127.0.0.1:PORT (run make train first)
	$(RUN) tabkit serve $(MODEL) --port $(PORT)

stages:
	$(RUN) tabkit stages

clean:            ## remove run outputs and generated data
	rm -rf runs data/toy
