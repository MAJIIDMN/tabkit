# tabkit

Tabular ML for rare-event decisions, with leakage-safe splits, calibration and cost-based thresholds.

[![ci](https://github.com/MAJIIDMN/tabkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/tabkit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Results](#results-on-the-toy-data) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Usage](#usage) · [Use it in a project](#use-it-in-a-project) · [Configuration](#configuration) · [Roadmap](#roadmap)

This is `make data eval` on a seeded synthetic transactions set (20,000 rows, 1.5% fraud), on a 2 vCPU machine, with no network and no API key. The seconds column varies between runs.

```text
| run             | model  | calibration | pr_auc | roc_auc | recall_at_fpr@0.01 | brier  | log_loss | ece    | cost (rule) | cost (0.5 raw) | seconds |
|-----------------|--------|-------------|--------|---------|--------------------|--------|----------|--------|-------------|----------------|---------|
| baseline-logreg | logreg | isotonic    | 0.4584 | 0.9472  | 0.5439             | 0.0073 | 0.0380   | 0.0029 | 2655        | 2620           | 2.13    |
| toy-hgb         | hgb    | isotonic    | 0.6686 | 0.9322  | 0.7193             | 0.0054 | 0.0425   | 0.0025 | 2040        | 2165           | 4.7     |
```

## Why

Tabular projects with a rare positive class keep making the same mistakes. They use a random split that lets aggregate features see the future, report accuracy on 1% positives, keep the default 0.5 threshold, and never check the probabilities. tabkit makes the fixes the defaults:

- A shuffled split on time-stamped data is refused unless the config opts in. Every time-aware split checks that training ends before calibration and test begin.
- Window features per entity (card, customer, device) only see rows strictly earlier in time. Tests prove that shuffling rows or editing future rows leaves them unchanged.
- Calibration and the decision threshold are fit on a calibration slice between train and test, never on the test slice.
- Every run writes a report and a model card. The report covers PR-AUC with a bootstrap 95% interval, recall at a fixed false-positive rate, and Brier before and after calibration. It also gives the total cost at the chosen threshold against 0.5, precision@N for a review team, PR-AUC per month and feature importance.
- `tabkit bench` ranks candidates over forward-moving folds, `tabkit drift` measures PSI between batches, and `tabkit score` or `POST /score` scores new rows with a saved model version.

Each step is a stage picked by name in YAML. A project swaps the dataset, the model or the threshold rule without editing the pipeline.

## Results on the toy data

The numbers below come from `make data eval bench` and `uv run tabkit train -c configs/toy.yaml` on the committed generator (seed 0). The data is synthetic. Fraud arrives in bursts on one card, with larger amounts and more night-time and online activity, and the signal weakens over the six months. **These numbers are a smoke test of the pipeline, not evidence about real fraud.**

| Metric (PRD) | Result | How |
|---|---|---|
| Leakage guard | a shuffled split or shuffled cv on time data raises `LeakageError`; tests pass | `make test` |
| PR-AUC, temporal holdout (5,000 newest rows, 57 positives) | HGB 0.6686 (95% interval 0.5429 to 0.7782) vs logistic 0.4584 (no-skill: 0.015) | `make eval`, `report.md` |
| PR-AUC, 3 rolling-origin folds | HGB 0.6225 ± 0.1737, logistic 0.4389 ± 0.1830, IsolationForest 0.2483 ± 0.1909 | `make bench` |
| Cost at chosen threshold vs 0.5 on raw scores | HGB 2040 vs 2165 (-5.8%); logistic 2655 vs 2620 (+1.3%) | `make eval` |
| Brier before / after isotonic calibration | HGB 0.0059 → 0.0054; logistic 0.0257 → 0.0073 | `make eval` |
| Review capacity, top 5 per day (HGB) | precision@5 0.191, 75.4% of positives caught over 45 days | `uv run tabkit train -c configs/toy.yaml` |
| Wall time on a 2 vCPU VPS | `make eval` 9.2 s, `make bench` 5.7 s | `time make eval`, `time make bench` |

What the tables show:

- ROC-AUC ranks the logistic model above boosting (0.947 vs 0.932) while PR-AUC says the opposite (0.458 vs 0.669). With 1.5% positives, PR-AUC is the metric that tracks how many flagged rows are real.
- The bootstrap interval for HGB's PR-AUC spans 0.54 to 0.78, and the fold-to-fold spread in the bench is ±0.17. On 57 test positives, a gap of a few points between two runs is noise.
- The cost threshold beats 0.5 for boosting but not for the logistic model. The threshold is chosen on the calibration month and does not transfer perfectly to the drifted test months. The report shows both numbers instead of hiding the miss.
- Isotonic calibration lowers Brier and ECE but raises log loss for boosting (0.033 → 0.043). Its step function gives probability 0 to some regions, and a few positives land there. Try `calibration: {impl: sigmoid}` when log loss matters.
- The unsupervised IsolationForest, trained without labels, reaches 0.25 PR-AUC: well above no-skill, well below the supervised models. It is the fallback when labels arrive late.

<img src="docs/images/reliability-toy-hgb.png" alt="Reliability diagram for toy-hgb: raw boosting scores sit below the diagonal above 0.2, isotonic-calibrated scores follow it more closely" width="420">

The reliability diagram above comes from `uv run tabkit train -c configs/toy.yaml -o plots=true` (needs the `plots` extra). Few test rows score above 0.2, so the upper bins rest on a handful of rows; `report.md` lists the row count per bin.

## How it works

```mermaid
flowchart LR
  D[dataset<br/>csv / synthetic / openml] --> V[schema validation]
  V --> F[features<br/>point-in-time windows]
  F --> S[split<br/>temporal_holdout + leakage guard]
  S -->|train| M[model + imbalance]
  S -->|calibration slice| C[calibration]
  M --> C
  C --> T[threshold<br/>cost / capacity / fixed]
  S -->|test slice| E[metrics + bootstrap intervals]
  T --> E
  E --> X[explain]
  X --> R["runs/name/vN/<br/>report · model card · metrics.json · model.joblib"]
  R --> SC[tabkit score · POST /score]
  R --> DR[tabkit drift]
```

`tabkit bench` replaces the single split with a `cv` stage and runs the same fit, calibrate, threshold and score path on every fold.

| Stage | Built-in implementations | What it does |
|---|---|---|
| `dataset` | `csv` (also Parquet), `synthetic`, `openml` | Loads rows. The `schema:` block declares target, time, entity, id, numeric and categorical columns, and validation reports every mismatch at once |
| `features` | `window`, `none` | Per-entity counts and sums over 1h/24h/7D, past mean, ratio to past mean, seconds since last row, hour and weekday; left-closed windows only |
| `split` | `temporal_holdout`, `random` | Oldest rows train, the next slice calibrates, the newest rows test. `random` is refused on time data unless `allow_leakage: true` |
| `cv` | `rolling_origin`, `group_kfold`, `stratified_kfold` | Folds for `tabkit bench`. Rolling origin moves the test window forward in time; the shuffled folds share the leakage guard |
| `imbalance` | `class_weight`, `undersample`, `none` | Balanced or fixed per-row weights, or a seeded random sample of negatives, on the training slice only |
| `model` | `hgb`, `logreg`, `isolation_forest`, `dummy`; extras: `lightgbm`, `xgboost`, `catboost`, `tabpfn` | scikit-learn pipelines whose encoders and scalers are fit on the training slice. `isolation_forest` ignores labels |
| `calibration` | `isotonic`, `sigmoid`, `none` | Fit on the calibration slice |
| `threshold` | `cost`, `capacity`, `fixed` | Minimise total cost from the cost matrix, flag the top N per period, or use a set cut-off |
| `metric` | `pr_auc`, `roc_auc`, `recall_at_fpr`, `brier`, `log_loss`, `ece` | Score metrics, chosen by name; each declares whether lower is better, which the bench uses to rank |
| `explain` | `permutation`, `linear`, `none` | Drop in test PR-AUC when a column is shuffled (any model), or exact log-odds contributions per column and row (logreg) |

`tabkit stages` prints this list from the registry, including any stage a plugin adds. [docs/architecture.md](docs/architecture.md) has the stage contracts and the leakage rules.

## Quick start

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
git clone https://github.com/MAJIIDMN/tabkit.git
cd tabkit
make setup        # uv sync --extra api: pandas, scikit-learn, pydantic, typer, fastapi + dev tools
make data         # writes data/toy/transactions.csv (seeded, 20,000 rows)
make eval         # logistic baseline vs boosting; writes runs/eval/report.md
```

`make data` prints:

```text
wrote data/toy/transactions.csv: 20000 rows, 300 positives (1.50%), 2024-01-01 00:48:51 .. 2024-06-28 23:42:31
```

`make eval` prints the comparison table shown at the top and writes one run folder per config under `runs/eval/`.

## Usage

### Train and register a model

```bash
uv run tabkit train -c configs/toy.yaml
```

```text
pr_auc 0.6686, roc_auc 0.9322, recall_at_fpr@0.01 0.7193, brier 0.0054, log_loss 0.0425, ece 0.0025
cost-minimising threshold 0.1250 (fn=100, fp=5, tp=5): cost 2040 vs 2165 at 0.5 on raw scores (-5.8%)
wrote runs/toy-hgb/v1/
```

Each `train` writes the next version folder, `runs/<name>/v1/`, `v2/`, and so on. A version folder holds these files:

- `report.md`: split, scores with 95% intervals, the decision table, precision@N, reliability tables, PR-AUC per month and feature importance.
- `model_card.md`: the portfolio model-card template, filled in.
- `metrics.json` and the resolved `config.yaml`.
- `model.joblib`: the model, calibrator and threshold rule. joblib files are pickles and run code when loaded, so `tabkit serve` and `load_bundle` should only load folders you trained or trust.
- `manifest.json`: the data hash plus the Python, tabkit, scikit-learn, pandas and numpy versions.

`--mlflow` also logs the run to MLflow (`uv sync --extra mlflow`).

### Rank candidates over time-ordered folds

```bash
make bench        # uv run tabkit bench -c configs/bench.yaml
```

```text
| rank | candidate | model | calibration | pr_auc | roc_auc | recall_at_fpr@0.01 | brier | log_loss | ece | cost | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | hgb | hgb | isotonic | 0.6225 ± 0.1737 | 0.9475 ± 0.0136 | 0.6752 ± 0.1361 | 0.0061 ± 0.0017 | 0.0364 ± 0.0053 | 0.0032 ± 0.0012 | 1125 ± 83 | 2.2 |
| 2 | logreg | logreg | isotonic | 0.4389 ± 0.1830 | 0.9463 ± 0.0168 | 0.5283 ± 0.1496 | 0.0079 ± 0.0012 | 0.0425 ± 0.0072 | 0.0042 ± 0.0020 | 1577 ± 146 | 0.49 |
| 3 | isolation_forest | isolation_forest | isotonic | 0.2483 ± 0.1909 | 0.8733 ± 0.0407 | 0.2780 ± 0.1632 | 0.0096 ± 0.0005 | 0.0610 ± 0.0155 | 0.0060 ± 0.0050 | 2427 ± 148 | 1.31 |
```

[configs/bench.yaml](configs/bench.yaml) names a base config and lists each candidate as a name plus an override. On time-stamped data the repeats are three forward-moving test windows (`rolling_origin`), because reshuffling would leak the future. On data without a time column, `stratified_kfold` repeats the k folds up to 3 times with new shuffles. `rank_by` picks the metric, or `cost`.

### Score new rows

```bash
uv run tabkit score runs/toy-hgb data/toy/later.csv --out runs/scores.csv
```

```text
scored 5000 rows with runs/toy-hgb/v1: flagged 205 (cost-minimising threshold 0.1250 (fn=100, fp=5, tp=5)); wrote runs/scores.csv
```

A model-name folder loads its newest version. The output has the id, the calibrated score and the rule's flag per row, and the target column may be absent. `data/toy/later.csv` is the 45-day batch that `make drift` creates.

> [!IMPORTANT]
> Window features see only the rows you pass in. Include each entity's recent history in the batch, or every card looks brand new. The drift check below shows what happens otherwise.

### Check a new batch for drift

```bash
uv run tabkit drift data/toy/transactions.csv data/toy/later.csv --model runs/toy-hgb
```

```text
| column | kind | PSI | status |
|---|---|---|---|
| prediction | score | 0.0214 | stable |
| past_count | numeric | 2.6701 | major |
| secs_since_last | numeric | 0.1995 | moderate |
| amount_vs_past_mean | numeric | 0.1851 | moderate |
| amount_past_mean | numeric | 0.1787 | moderate |
| merchant_category | categorical | 0.0178 | stable |
| amount | numeric | 0.0098 | stable |
```

The raw columns are stable. `past_count` is not, because the later batch was scored without the six months of history before it. That is the mistake from the note above, and PSI on the model's features catches it. Without `--model` (`make drift`), tabkit infers the columns from the CSVs and leaves out ids and timestamps. It also includes the target if the file has one, which then measures label drift.

### Serve the model

```bash
make serve        # uv run tabkit serve runs/toy-hgb --port 8000, bound to 127.0.0.1
```

```bash
curl -s -X POST 127.0.0.1:8000/score -H 'content-type: application/json' -d '{"rows": [{"transaction_id": "t1", "timestamp": "2024-07-01T09:30:00", "card_id": "c0007", "amount": 42.5, "merchant_category": "grocery", "channel": "pos"}, {"transaction_id": "t2", "timestamp": "2024-07-01T09:31:00", "card_id": "c0007", "amount": 980.0, "merchant_category": "electronics", "channel": "online"}]}'
```

```text
{"rule":"cost-minimising threshold 0.1250 (fn=100, fp=5, tp=5)","results":[{"transaction_id":"t1","score":0.0,"flag":false},{"transaction_id":"t2","score":0.7648753782234924,"flag":true}]}
```

`GET /health` names the model and version. Rows that break the schema get a 422 that lists the missing columns.

### Try a real dataset

```bash
uv run tabkit train -c configs/openml-credit-g.yaml
```

```text
pr_auc 0.5529, roc_auc 0.7432, brier 0.1771, log_loss 0.5266
cost-minimising threshold 0.1849 (fn=5, fp=1, tp=0): cost 159 vs 293 at 0.5 on raw scores (-45.7%)
wrote runs/openml-credit-g/v1/
```

German credit (OpenML id 31) downloads once into `data/openml/`. It has no time column, so the config uses the stratified `random` split. With the dataset's 5:1 cost matrix, the cost threshold flags 195 of 300 test applicants and misses 9 of 90 bad ones. At 0.5 the model flags 59 and misses 54.

## Use it in a project

Point a config at your file and describe its columns:

```yaml
name: churn-hgb
dataset: {impl: csv, path: data/customers.csv}
schema:
  target: churned
  time: snapshot_date
  entity: customer_id
  numeric: [tenure_months, monthly_spend]
  categorical: [plan, region]
features: {impl: window, value: monthly_spend, windows: [30D, 90D]}
split: {impl: temporal_holdout, calibration: 0.15, test: 0.25}
imbalance: {impl: class_weight}
model: {impl: hgb}
calibration: {impl: sigmoid}
threshold: {impl: cost}
explain: {impl: permutation}
evaluation:
  costs: {fn: 300, fp: 20, tp: 20}
```

Then run `uv run tabkit train -c configs/churn.yaml`. To compare variants, give each its own config (use `extends: toy.yaml` to inherit the rest) and run `uv run tabkit eval -c configs/a.yaml -c configs/b.yaml`, or list them as candidates in a bench file.

To add your own stage, register it in a module of your project and list that module under `plugins:`. This model is [tests/plugin_example.py](tests/plugin_example.py), which the test suite runs through the full pipeline:

```python
from pydantic import BaseModel
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

from tabkit.core.registry import MODELS
from tabkit.models import SklearnModel, linear_preprocessor


class ExtraTreesParams(BaseModel):
    n_estimators: int = 200
    min_samples_leaf: int = 5


@MODELS.register("extra_trees", ExtraTreesParams)
def extra_trees(params: ExtraTreesParams, numeric, categorical, seed=0):
    """Extremely randomised trees on one-hot and scaled columns."""
    pipe = Pipeline(
        [
            ("prep", linear_preprocessor(numeric, categorical)),
            ("model", ExtraTreesClassifier(**params.model_dump(), random_state=seed, n_jobs=1)),
        ]
    )
    return SklearnModel(pipe, [*categorical, *numeric])
```

```yaml
plugins: [myproject.stages]
model: {impl: extra_trees, n_estimators: 300}
```

The other registries work the same way: `DATASETS`, `FEATURES`, `SPLITS`, `CV`, `IMBALANCE`, `CALIBRATION`, `THRESHOLDS`, `METRICS` and `EXPLAIN` in `tabkit.core.registry`, with the contracts in `tabkit.core.stages`.

### Optional extras

| Extra | Adds | Install |
|---|---|---|
| `api` | `tabkit serve` and `POST /score` (installed by `make setup` and CI) | `uv sync --extra api` |
| `plots` | `plots: true` writes `reliability.png` and `stability.png` into the run folder | `uv sync --extra plots` |
| `mlflow` | `tabkit train --mlflow` | `uv sync --extra mlflow` |
| `lightgbm`, `xgboost`, `catboost` | models of the same name on ordinal-coded categories | `uv sync --extra lightgbm` (and so on) |
| `tabpfn` | the TabPFN foundation model; pulls torch and downloads weights, a GPU is advised; takes no sample weights | `uv sync --extra tabpfn` |
| `parquet` | `.parquet` paths for the `csv` dataset | `uv sync --extra parquet` |

CI installs only `api`. The boosting, TabPFN and MLflow adapters are tested against stand-in modules, and the tests against the real libraries skip when they are missing. Name every extra you want in one `uv sync`, because a plain `uv sync` removes extras it was not told about.

## Configuration

A config is one YAML file; [configs/toy.yaml](configs/toy.yaml) sets most sections.

| Key | Meaning |
|---|---|
| `extends` | Parent YAML, deep-merged underneath; a section that names a different `impl` replaces the parent's |
| `dataset`, `features`, `split`, `imbalance`, `model`, `calibration`, `threshold`, `explain` | `{impl: <name>, ...params}`; unknown params are rejected |
| `schema` | `target`, `time`, `entity`, `id`, `numeric`, `categorical` |
| `metrics` | Names, or `{impl: recall_at_fpr, fpr: 0.01}` for params; the label becomes `recall_at_fpr@0.01`, and two metrics with the same label are rejected |
| `evaluation.costs` | Cost per row for `fn`, `fp`, `tp`, `tn`; used by the `cost` threshold and the cost columns |
| `evaluation.capacity` | `n` rows per `period` (pandas frequency); used by `capacity` and the precision@N section |
| `evaluation.stability_period` | Period for the PR-AUC-over-time table (default `MS`, month start) |
| `evaluation.bootstrap` | Resamples for the 95% intervals (default 200; 0 turns them off) |
| `plugins` | Modules imported before the stages are built |
| `plots` | Write PNG figures (needs the `plots` extra) |
| `output_dir` | Parent folder for run outputs (default `runs`) |

A bench file has `name`, `base`, `cv`, `rank_by`, `candidates` (each `name` plus an optional `override`) and `output_dir`.

Any key can be overridden from the command line: `uv run tabkit train -c configs/toy.yaml -o model.max_iter=400 -o evaluation.costs.fn=250`. For `bench`, overrides of bench keys (`cv.folds=2`) change the bench and every other key applies to each candidate.

## Data

The toy set comes from [src/tabkit/data/synthetic.py](src/tabkit/data/synthetic.py) with a fixed seed, so nothing is downloaded and `data/` stays out of git. [data/README.md](data/README.md) covers the toy columns. It also lists real fraud datasets (IEEE-CIS, PaySim, ULB credit card) with their licenses and how to point a config at them, and explains the OpenML loader.

## Repository layout

```text
configs/            toy.yaml (HGB + isotonic + cost), baseline.yaml (logistic), capacity.yaml (top 5 per day),
                    bench.yaml (3 candidates x 3 rolling folds), openml-credit-g.yaml
data/README.md      toy columns, real datasets and licenses; generated files land in data/toy/ (ignored)
docs/               architecture.md, images/
src/tabkit/
  core/             schema, stage protocols, stage registry
  data/             csv, synthetic and openml loaders, schema validation, generator
  features.py       point-in-time window features
  split.py          temporal holdout, guarded random split, cv folds, leakage guard
  models.py         logreg, hgb, isolation forest, dummy; class weights, undersampling
  external_models.py  lightgbm, xgboost, catboost, tabpfn adapters (extras)
  calibration.py    sigmoid, isotonic
  threshold.py      cost, capacity, fixed
  metrics.py        score metrics, decision cost, precision@N, reliability, per-period PR-AUC, bootstrap
  explain.py        permutation importance, linear contributions
  pipeline.py       one config end to end
  bench.py          candidates x cv folds -> ranked table
  versions.py       numbered model folders, load and score
  monitor.py        PSI per feature and for scores
  report.py         report.md, model_card.md, metrics.json, model.joblib, comparison table
  plots.py          optional figures; tracking.py: optional MLflow logging; api.py: optional FastAPI app
  cli.py            tabkit data make-toy | train | eval | bench | score | drift | serve | stages
tests/              unit/ and integration/
```

## Development

```bash
make lint         # ruff check + ruff format --check
make test         # pytest
make hooks        # install the pre-commit hooks
```

```text
132 passed, 5 skipped in 23.03s
```

That is a clean clone after `make setup`. The skipped tests need lightgbm, xgboost, catboost or matplotlib (the `plots` extra); with `uv sync --extra api --extra plots`, the two plot tests run as well. CI (`.github/workflows/ci.yml`) runs `uv sync --frozen --extra api`, lint, tests and `make data eval bench` on every push to `main` and on pull requests.

## Limitations

- The cost threshold is chosen on the same calibration slice the calibrator was fit on, so it is slightly optimistic. A separate threshold slice would cost training data on small sets.
- Costs are fixed per row. Real fraud losses scale with the amount; an amount-dependent cost is not supported.
- Window features are computed with pandas over the whole frame. That is fine for tens of thousands of rows; millions would need a polars or SQL backend.
- Scoring and serving compute window features from the rows passed in, with no feature store behind them.
- The capacity rule ranks calibrated scores. Isotonic calibration creates ties, which are broken by row order.
- Only binary classification.

## Roadmap

Built:

- [x] Dataset loader, schema validation, seeded synthetic generator, OpenML loader
- [x] Temporal holdout and leakage guard; point-in-time window features
- [x] Rolling-origin, group k-fold and repeated stratified folds; `tabkit bench` with a ranked table
- [x] Logistic regression, HistGradientBoosting, IsolationForest, dummy; class weights and undersampling
- [x] PR-AUC, ROC-AUC, recall@FPR, Brier, log loss, ECE, cost, precision@N, per-period PR-AUC, bootstrap intervals
- [x] Sigmoid and isotonic calibration; cost, capacity and fixed thresholds
- [x] Permutation importance and linear contributions
- [x] Markdown report, model card, `metrics.json`; versioned model folders; `tabkit score`; `tabkit drift` (PSI)
- [x] FastAPI `POST /score`; LightGBM, XGBoost, CatBoost, TabPFN, MLflow and plot extras

Not planned in the kit (a project can add them as plugins):

- [ ] SHAP explanations (heavy dependencies; permutation and linear explanations cover the baseline)
- [ ] SMOTE (it needs encoded features inside each model pipeline; class weights and undersampling cover imbalance)
- [ ] polars backend for window features, amount-dependent costs

## Projects built on it

None yet. It is the base for the portfolio projects fraud-anomaly-detection, tabular-foundation-models and production-ml-pipeline.

## License

MIT, see [LICENSE](LICENSE). The synthetic data is generated by code in this repository under the same license. Real datasets listed in `data/README.md` keep their own licenses.
