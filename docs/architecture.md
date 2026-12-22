# Architecture

tabkit runs one config through a fixed sequence of stages. The sequence lives in
`src/tabkit/pipeline.py`. Each stage implementation is looked up by name in a registry
(`src/tabkit/core/registry.py`), so the pipeline has no `if model == ...` branches.

## Run order (`tabkit train`, `tabkit eval`)

`pipeline.prepare` covers steps 1 and 2, `pipeline.fit_and_score` covers steps 4 to 8, and
`pipeline.run` adds the split, the bootstrap intervals, the explanations and the run metadata.

1. **dataset** `load() -> DataFrame`, then `validate(frame, schema)`. It checks required columns, a
   binary target with both classes, parseable times (stored as naive UTC) and numeric columns, and
   reports every problem in one `SchemaError`.
2. **features** `transform(frame, schema) -> Features` adds columns and returns the numeric and
   categorical lists the model may use.
3. **split** `split(frame, schema) -> Split(train, calibration, test)`. When the schema has a time
   column and the splitter has `respects_time = True`, the pipeline also runs
   `check_temporal_order`.
4. **imbalance** `weights(y_train) -> array | None`. A weight of 0 drops the row before fitting
   (undersampling). An all-ones result is passed on as no weights.
5. **model** `fit(X, y, sample_weight)`, `predict_proba(X) -> score in [0, 1]`. Built-ins are
   scikit-learn pipelines, so preprocessing is fit on the training slice only.
6. **calibration** `fit(raw_scores_cal, y_cal)`, `transform(scores)`.
7. **threshold** `fit(scores_cal, y_cal, frame_cal)`, `decide(scores, frame) -> bool flags`.
8. **metrics** on the test slice. These are each configured score metric on raw and calibrated
   scores, the decision summary for the chosen rule and for 0.5 on raw scores, precision@N per
   period, the reliability tables and PR-AUC per period.
9. **intervals** (`evaluation.bootstrap > 0`): percentile intervals over resampled test rows for
   each calibrated metric and for the chosen rule's total cost.
10. **explain** `explain(model, test_frame, y_test, columns) -> dict | None` on the test slice.
11. **report** writes `metrics.json`, `report.md`, `model_card.md`, `config.yaml`, `model.joblib`
    and, with `plots: true`, PNG figures. `tabkit train` writes into the next version folder
    `runs/<name>/v<N>/` and adds `manifest.json` (`versions.save_version`). `tabkit eval` writes
    plain folders under `runs/eval/`.

## Bench (`tabkit bench`)

`bench.load_bench` builds one full pipeline config per candidate: the `base` config plus the
candidate's `override`. Every candidate must report the same metrics. `run_bench` asks the `cv`
stage for folds (`folds(frame, schema) -> list[Split]`). It checks the temporal order of folds from
time-respecting splitters, and calls `fit_and_score` on each fold. Candidates are ranked by the
mean of `rank_by` across folds. The direction comes from the metric itself (`lower_is_better`),
and `cost` ranks ascending.

## Scoring and monitoring

`versions.load_bundle(path)` loads a version folder, or the newest version under a model-name
folder, and warns when the saved library versions differ from the installed ones.
`Bundle.score(frame)` validates rows without requiring the target, recomputes the feature stage on
those rows, then applies the model, the calibrator and the threshold rule. `tabkit score`,
`tabkit serve` (`api.create_app`) and `tabkit drift --model` all go through it.

`monitor.psi` bins numeric columns at the reference's quantiles, with missing values as their own
bin. `monitor.psi_categorical` compares category shares, and categories unseen in the reference
count as a shift. Shares are floored at 1e-4 so empty bins stay finite.

## Leakage rules

| Rule | Where | Test |
|---|---|---|
| A random split or shuffled cv on data with a time column raises `LeakageError` unless `allow_leakage: true`, and then warns | `split.refuse_shuffle_on_time` | `tests/unit/test_split.py`, `tests/unit/test_cv.py` |
| Train ends before calibration starts, calibration ends before test starts | `split.check_temporal_order` | `tests/unit/test_split.py` |
| The temporal holdout and rolling-origin folds cut at timestamps, so rows sharing a timestamp stay in one slice | `split.TemporalHoldout`, `split.RollingOrigin` | `tests/unit/test_split.py`, `tests/unit/test_cv.py` |
| Group k-fold keeps each entity inside one slice, calibration included | `split.GroupKFoldCV` | `tests/unit/test_cv.py` |
| Window features see only rows of the same entity with a strictly earlier timestamp (left-closed windows) | `features.WindowFeatures` | hand-computed example, shuffle invariance and future-edit invariance in `tests/unit/test_features.py` |
| Encoders, scalers, class weights and undersampling use the training slice only | `models`, `pipeline` | `tests/unit/test_models.py`, `tests/integration/test_pipeline.py` |
| Calibration and thresholds are fit on the calibration slice and reported on the test slice | `pipeline.fit_and_score` | `tests/integration/test_pipeline.py` |
| Explanations are measured on the test slice | `pipeline.run` | `tests/unit/test_explain.py` |

Window features are computed once over the full time-sorted frame. This is deliberate: a test row
keeps its real history from the training period, as it would in production, and the left-closed
window keeps the future out. At scoring time there is no such frame, so the caller must pass the
history (see the README's scoring note).

## Adding a stage

Write a factory that takes a pydantic params model, plus the dependencies the pipeline passes,
and returns an object that satisfies the protocol in `src/tabkit/core/stages.py`. Register it
with the matching registry and list the module under `plugins:` in the config. Dependencies
passed today:

| Registry | Keyword arguments |
|---|---|
| `MODELS` | `numeric`, `categorical`, `seed` |
| `THRESHOLDS` | `costs`, `capacity`, `time` (accept `**_` for the ones you do not use) |
| others | none |

A metric factory returns `fn(y, scores) -> float`. Wrap it so that it sets
`fn.lower_is_better = True` when it is an error measure, so the bench ranks it correctly. The
first line of the factory's docstring is what `tabkit stages` prints.

Optional libraries follow one pattern (`external_models.py`, `plots.py`, `tracking.py`,
`api.py`). The import happens inside the function that needs it, and a missing library raises an
`ImportError` that names the `uv sync --extra ...` command.
