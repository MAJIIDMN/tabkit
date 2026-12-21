# tabkit

A tabular ML pipeline for rare-event decisions (fraud, churn, credit) where the honest choice is the default: temporal splits with a leakage guard, point-in-time entity features, calibration on a separate slice, cost-based thresholds, and a model card per run.

[![ci](https://github.com/MAJIIDMN/tabkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/tabkit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Results](#results-on-the-toy-data) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Use it in a project](#use-it-in-a-project) · [Configuration](#configuration) · [Roadmap](#roadmap)

This is `make data eval` on a seeded synthetic transactions set (20,000 rows, 1.5% fraud), on a CPU, with no network and no API key (the seconds column varies between runs):

```text
| run             | model  | calibration | pr_auc | roc_auc | recall_at_fpr@0.01 | brier  | log_loss | ece    | cost (rule) | cost (0.5 raw) | seconds |
|-----------------|--------|-------------|--------|---------|--------------------|--------|----------|--------|-------------|----------------|---------|
| baseline-logreg | logreg | isotonic    | 0.4584 | 0.9472  | 0.5439             | 0.0073 | 0.0380   | 0.0029 | 2655        | 2620           | 0.45    |
| toy-hgb         | hgb    | isotonic    | 0.6686 | 0.9322  | 0.7193             | 0.0054 | 0.0425   | 0.0025 | 2040        | 2165           | 0.91    |
```

## Why

Tabular projects with a rare positive class keep making the same mistakes: a random split that lets aggregate features see the future, accuracy reported on 1% positives, the default 0.5 threshold, and probabilities nobody checked. tabkit encodes the fixes as defaults:

- A random split on time-stamped data is refused unless the config opts in, and every time-aware split checks that training ends before calibration and test begin.
- Window features per entity (card, customer, device) only see rows strictly earlier in time. Tests prove that shuffling rows or editing future rows leaves them unchanged.
- Calibration and the decision threshold are fit on a calibration slice between train and test, never on the test slice.
- Every run writes a report with PR-AUC, recall at a fixed false-positive rate, Brier before and after calibration, total cost at the chosen threshold against 0.5, precision@N for a review team, PR-AUC per month, and a model card.

Each step is a stage picked by name in YAML. A project swaps the dataset, the model or the threshold rule without editing the pipeline.

## Results on the toy data

The numbers come from `make data eval` and `tabkit train -c configs/*.yaml` on the committed generator (seed 0). The data is synthetic: fraud arrives in bursts on one card with larger amounts, more night-time and online activity, and the signal weakens over the six months. **These are smoke-test numbers for the pipeline, not evidence about real fraud.**

| Metric (PRD) | Result | How |
|---|---|---|
| Leakage guard | random split on time data raises `LeakageError`; tests pass | `make test` |
| PR-AUC, temporal holdout (5,000 newest rows, 57 positives) | HGB 0.6686 vs logistic baseline 0.4584 (no-skill: 0.015) | `make eval` |
| Cost at chosen threshold vs 0.5 on raw scores | HGB 2040 vs 2165 (-5.8%); logistic 2655 vs 2620 (+1.3%) | `make eval` |
| Brier before / after isotonic calibration | HGB 0.0059 → 0.0054; logistic 0.0257 → 0.0073 | `make eval` |
| Review capacity, top 5 per day (HGB) | precision@5 0.191, 75.4% of positives caught over 45 days | `tabkit train -c configs/toy.yaml` |
| Wall time of `make eval` (both configs, 2 vCPU VPS) | 3.0 s | `time make eval` |

What the table shows:

- ROC-AUC ranks the logistic model above boosting (0.947 vs 0.932) while PR-AUC says the opposite (0.458 vs 0.669). With 1.5% positives, PR-AUC is the metric that tracks how many flagged rows are real.
- The cost threshold beats 0.5 for boosting, but not for the logistic model: the threshold chosen on the calibration month does not transfer perfectly to the drifted test months. The report shows both numbers instead of hiding the miss.
- Isotonic calibration lowers Brier and ECE but raises log loss for boosting (0.033 → 0.043): its step function assigns probability 0 to some regions, and a few positives land there. Try `calibration: {impl: sigmoid}` when log loss matters.

## How it works

```mermaid
flowchart LR
  D[dataset<br/>csv / synthetic] --> V[schema validation]
  V --> F[features<br/>point-in-time windows]
  F --> S[split<br/>temporal_holdout + leakage guard]
  S -->|train| M[model + imbalance weights]
  S -->|calibration slice| C[calibration]
  M --> C
  C --> T[threshold<br/>cost / capacity / fixed]
  S -->|test slice| E[metrics]
  T --> E
  E --> R[report.md · model_card.md<br/>metrics.json · model.joblib]
```

| Stage | Built-in implementations | What it does |
|---|---|---|
| `dataset` | `csv` (also Parquet), `synthetic` | Loads rows; the `schema:` block declares target, time, entity, id, numeric and categorical columns, and validation reports every mismatch at once |
| `features` | `window`, `none` | Per-entity counts and sums over 1h/24h/7D, past mean, ratio to past mean, seconds since last row, hour and weekday; left-closed windows only |
| `split` | `temporal_holdout`, `random` | Oldest rows train, the next slice calibrates, the newest rows test; `random` is refused on time data unless `allow_leakage: true` |
| `imbalance` | `class_weight`, `none` | Balanced (or fixed) per-row weights on the training slice only |
| `model` | `hgb`, `logreg`, `dummy` | scikit-learn pipelines; encoders and scalers are fit on the training slice |
| `calibration` | `isotonic`, `sigmoid`, `none` | Fit on the calibration slice |
| `threshold` | `cost`, `capacity`, `fixed` | Minimise total cost from the cost matrix, flag the top N per period, or a set cut-off |
| `metric` | `pr_auc`, `roc_auc`, `recall_at_fpr`, `brier`, `log_loss`, `ece` | Score metrics, chosen by name in the config |

`tabkit stages` prints this list from the registry, including any stage a plugin adds. [docs/architecture.md](docs/architecture.md) has the stage contracts and the leakage rules.

## Quick start

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
git clone https://github.com/MAJIIDMN/tabkit.git
cd tabkit
make setup        # uv sync: pandas, scikit-learn, pydantic, typer + dev tools
make data         # writes data/toy/transactions.csv (seeded, 20,000 rows)
make eval         # logistic baseline vs boosting; writes runs/eval/report.md
```

`make data` prints:

```text
wrote data/toy/transactions.csv: 20000 rows, 300 positives (1.50%), 2024-01-01 00:48:51 .. 2024-06-28 23:42:31
```

Train one config and read its report and model card:

```bash
uv run tabkit train -c configs/toy.yaml
```

```text
pr_auc 0.6686, roc_auc 0.9322, recall_at_fpr@0.01 0.7193, brier 0.0054, log_loss 0.0425, ece 0.0025
cost-minimising threshold 0.1250 (fn=100, fp=5, tp=5): cost 2040 vs 2165 at 0.5 on raw scores (-5.8%)
wrote runs/toy-hgb/
```

`runs/toy-hgb/` holds `report.md` (split, scores raw and calibrated, decision table, precision@N, reliability tables, PR-AUC per month), `model_card.md` (the portfolio model-card template, filled in), `metrics.json`, the resolved `config.yaml` and `model.joblib`.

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
evaluation:
  costs: {fn: 300, fp: 20, tp: 20}
```

Then run `uv run tabkit train -c configs/churn.yaml`. To compare variants, give each its own config (use `extends: toy.yaml` to inherit the rest) and run `uv run tabkit eval -c configs/a.yaml -c configs/b.yaml`.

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

The other registries work the same way: `DATASETS`, `FEATURES`, `SPLITS`, `IMBALANCE`, `CALIBRATION`, `THRESHOLDS` and `METRICS` in `tabkit.core.registry`, with the contracts in `tabkit.core.stages`.

## Configuration

A config is one YAML file; [configs/toy.yaml](configs/toy.yaml) sets every section.

| Key | Meaning |
|---|---|
| `extends` | Parent YAML, deep-merged underneath; a section that names a different `impl` replaces the parent's |
| `dataset`, `features`, `split`, `imbalance`, `model`, `calibration`, `threshold` | `{impl: <name>, ...params}`; unknown params are rejected |
| `schema` | `target`, `time`, `entity`, `id`, `numeric`, `categorical` |
| `metrics` | Names, or `{impl: recall_at_fpr, fpr: 0.01}` for params |
| `evaluation.costs` | Cost per row for `fn`, `fp`, `tp`, `tn`; used by the `cost` threshold and the cost columns |
| `evaluation.capacity` | `n` rows per `period` (pandas frequency); used by `capacity` and the precision@N section |
| `evaluation.stability_period` | Period for the PR-AUC-over-time table (default `MS`, month start) |
| `plugins` | Modules imported before the stages are built |
| `output_dir` | Parent folder for run outputs (default `runs`) |

Any key can be overridden from the command line: `uv run tabkit train -c configs/toy.yaml -o model.max_iter=400 -o evaluation.costs.fn=250`.

## Data

The toy set comes from [src/tabkit/data/synthetic.py](src/tabkit/data/synthetic.py) with a fixed seed, so nothing is downloaded and `data/` stays out of git. [data/README.md](data/README.md) lists real fraud datasets (IEEE-CIS, PaySim, ULB credit card) with their licenses and how to point a config at them.

## Repository layout

```text
configs/            toy.yaml (HGB + isotonic + cost), baseline.yaml (logistic), capacity.yaml (top 5 per day)
data/README.md      real datasets and licenses; generated files land in data/toy/ (ignored)
docs/               architecture.md
src/tabkit/
  core/             schema, stage protocols, registry
  data/             loaders, schema validation, synthetic generator
  features.py       point-in-time window features
  split.py          temporal holdout, guarded random split, leakage guard
  models.py         logreg, hgb, dummy; class weights
  calibration.py    sigmoid, isotonic
  threshold.py      cost, capacity, fixed
  metrics.py        score metrics, decision cost, precision@N, reliability, per-period PR-AUC
  pipeline.py       runs one config end to end
  report.py         report.md, model_card.md, metrics.json, model.joblib, comparison table
  cli.py            tabkit data make-toy | train | eval | stages
tests/              unit/ and integration/ (70 tests)
```

## Development

```bash
make lint         # ruff check + ruff format --check
make test         # pytest
make hooks        # install the pre-commit hooks
```

```text
70 passed in 6.77s
```

CI (`.github/workflows/ci.yml`) runs `uv sync --frozen`, lint, tests and `make data eval` on every push to `main` and on pull requests.

## Limitations

- One temporal holdout per run: no repeated splits and no confidence intervals yet, so differences of a few points on 57 test positives are within noise.
- Costs are fixed per row. Real fraud losses scale with the amount; an amount-dependent cost is not supported yet.
- Window features are computed with pandas over the whole frame. That is fine for tens of thousands of rows; for millions, a polars or SQL backend is on the roadmap.
- The capacity rule ranks calibrated scores; isotonic calibration creates ties, which are broken by row order.
- Only binary classification.

## Roadmap

Built (the must cut of the PRD):

- [x] Dataset loader, schema validation, seeded synthetic generator
- [x] Temporal holdout and leakage guard; point-in-time window features
- [x] Logistic regression, HistGradientBoosting, dummy; class weights
- [x] PR-AUC, ROC-AUC, recall@FPR, Brier, log loss, ECE, cost, precision@N, per-period PR-AUC
- [x] Sigmoid and isotonic calibration; cost, capacity and fixed thresholds
- [x] Markdown report, model card, `metrics.json`; CLI `data make-toy`, `train`, `eval`, `stages`

Next:

- [ ] `tabkit bench`: several models × repeated temporal CV (≤ 3 repeats) → ranked table
- [ ] Registry folder with load and `tabkit score MODEL_DIR input.csv`
- [ ] `tabkit drift REF.csv NEW.csv`: PSI per feature and prediction drift
- [ ] Explanations: permutation importance, per-row contributions for linear models, SHAP extra
- [ ] Optional FastAPI `POST /score`
- [ ] Rolling-origin and group k-fold splits; IsolationForest; random undersampling
- [ ] Extras: LightGBM, XGBoost, CatBoost, TabPFN adapters; OpenML loader; SMOTE via imbalanced-learn

## Projects built on it

None yet. It is the base for the portfolio projects fraud-anomaly-detection, tabular-foundation-models and production-ml-pipeline.

## License

MIT, see [LICENSE](LICENSE). The synthetic data is generated by code in this repository under the same license. Real datasets listed in `data/README.md` keep their own licenses.
