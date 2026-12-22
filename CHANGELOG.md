# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-22

### Fixed

- PR-AUC per period labels keep the time of day for sub-daily periods (e.g. `6h`), so
  periods within one day no longer share the same date label.

## [0.1.1] - 2026-12-22

### Fixed

- Schema validation keeps float32 numeric columns as float32 instead of upcasting them to
  float64, so a large float32 frame (e.g. 284,807 x 30) keeps half the memory.

## [0.1.0] - 2026-12-22

First release.

### Added

- Pipeline of stages picked by name in YAML, with a registry per stage, `extends:` for config
  inheritance, `-o key.path=value` overrides and `plugins:` for project stages.
- Datasets: CSV or Parquet loader, an OpenML loader that maps a positive label to 1, and a seeded
  fraud-like synthetic generator (`tabkit data make-toy`). Schema validation reports every
  problem in one error and rejects non-binary targets.
- Splits: temporal holdout cut at timestamps, and a random split that is refused on time-stamped
  data unless `allow_leakage` is set. Every time-aware split checks that train ends before
  calibration and test begin.
- Cross-validation stage: rolling origin, group k-fold and up to 3 repeats of stratified k-fold.
  The shuffled folds share the leakage guard.
- Point-in-time window features per entity (counts, sums, past mean, ratio to past mean,
  seconds since last row) from left-closed windows only.
- Models: logistic regression, HistGradientBoosting, an unsupervised IsolationForest and a
  prior-only dummy. LightGBM, XGBoost, CatBoost and TabPFN adapters are behind extras.
- Imbalance handling on the training slice only: class weights and seeded undersampling.
- Sigmoid and isotonic calibration, fit on a separate calibration slice.
- Thresholds: cost-matrix minimiser, top-N per period for a review team, and a fixed cut-off.
- Metrics: PR-AUC, ROC-AUC, recall at a fixed false-positive rate, Brier, log loss and ECE.
  Every run also reports total cost against 0.5 on raw scores, precision@N, reliability tables,
  PR-AUC per period and bootstrap 95% intervals.
- Explanations on the test slice: permutation importance for any model and exact log-odds
  contributions for logistic regression.
- Run outputs: `report.md`, a model card, `metrics.json`, the resolved config and the saved
  model. Optional reliability and stability figures come with the `plots` extra.
- `tabkit train` saves numbered model versions with a manifest of the data hash and library
  versions. It can also log runs to MLflow with the `mlflow` extra.
- `tabkit eval` compares configs, and `tabkit bench` ranks candidate pipelines over cv folds
  by each metric's declared direction.
- `tabkit score` scores a CSV with a saved version, and `tabkit drift` computes PSI per feature
  and for the model's scores.
- `tabkit serve` exposes `POST /score` and `GET /health` behind the `api` extra.
- Make targets `setup`, `data`, `train`, `eval`, `bench`, `drift`, `serve`, `test` and `lint`.
  CI runs lint, tests and `make data eval bench` offline.

[Unreleased]: https://github.com/MAJIIDMN/tabkit/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/MAJIIDMN/tabkit/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/MAJIIDMN/tabkit/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/MAJIIDMN/tabkit/releases/tag/v0.1.0
