# Data

Nothing in this folder is committed except this file.

## Toy set (default)

`make data` (or `uv run tabkit data make-toy`) writes `data/toy/transactions.csv`: 20,000
synthetic card transactions over 180 days, 1.5% fraud, seed 0. The generator is
`src/tabkit/data/synthetic.py` (MIT, same as the code).

| Column | Type | Notes |
|---|---|---|
| `transaction_id` | id | `t000000` … |
| `timestamp` | time | 2024-01-01 to 2024-06-28 |
| `card_id` | entity | 800 cards |
| `amount` | numeric | log-normal per card; fraud is larger on average, with overlap |
| `merchant_category` | categorical | 7 categories; fraud leans to electronics, digital, travel |
| `channel` | categorical | `online` / `pos`; fraud leans online, less so over time |
| `is_fraud` | target | fraud comes in short bursts (1 + Poisson(2) rows) on one card |

The signal weakens over the period (concept drift) and some legitimate rows share each fraud trait
(bursts, large amounts, night hours), so no single column separates the classes. Metrics on this set
test the pipeline, not fraud detection.

## Real datasets

Download them yourself; none is fetched by CI. Check each license before use.

| Dataset | Size | License / terms | Config notes |
|---|---|---|---|
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) | 590k transactions | Kaggle competition rules (no redistribution) | `TransactionDT` is seconds from a reference point: convert to a timestamp first; `card1` as entity |
| [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | 6.3M rows | see the dataset page on Kaggle | `step` is an hour index: convert to a timestamp; `nameOrig` as entity |
| [Credit Card Fraud (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | 284,807 rows, 492 frauds | ODbL 1.0 | `Time` is seconds from the first row; no entity column, so use `features: {impl: none}` |

Point a config at the file with `dataset: {impl: csv, path: data/<file>.csv}` (or `.parquet` after
`uv sync --extra parquet`) and describe its columns under `schema:`.

## OpenML

`dataset: {impl: openml, data_id: <id>, positive: <label>}` (or `name:` instead of `data_id:`)
downloads an [OpenML](https://www.openml.org) dataset once into `data/openml/` (ignored by git)
and maps the target to 1 for the `positive` label. This is the only loader that needs the network,
and only on first use. `configs/openml-credit-g.yaml` uses German credit (id 31, 1,000 rows,
licence listed as "Public" on OpenML, originally from the UCI repository), which
has no time column, so it uses the stratified `random` split.
