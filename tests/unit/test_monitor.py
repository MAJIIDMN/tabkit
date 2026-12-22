import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tabkit.cli import app
from tabkit.data.synthetic import make_transactions
from tabkit.monitor import drift_table, psi, psi_categorical

rng = np.random.default_rng(0)


def test_psi_is_near_zero_for_the_same_distribution():
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.01


def test_psi_flags_a_one_sigma_shift_as_major():
    # Worked value: PSI of N(0,1) vs N(1,1) is about 1.0 with decile bins.
    assert psi(rng.normal(size=5000), rng.normal(1.0, 1.0, size=5000)) > 0.25


def test_psi_handles_constant_reference():
    assert psi(np.zeros(100), np.zeros(100)) == pytest.approx(0.0)


def test_psi_separates_a_rare_binary_flag():
    ref = np.r_[np.zeros(985), np.ones(15)]
    new = np.r_[np.zeros(800), np.ones(200)]
    assert psi(ref, new) > 0.25


def test_categorical_psi_counts_unseen_categories():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    assert psi_categorical(ref, ref.copy()) == pytest.approx(0.0)
    assert psi_categorical(ref, pd.Series(["a"] * 50 + ["c"] * 50)) > 0.25


def test_drift_table_infers_columns_and_skips_ids():
    ref = make_transactions(n_rows=3000, seed=0)
    new = make_transactions(n_rows=3000, seed=1)
    new["amount"] *= 3
    rows = {r["column"]: r for r in drift_table(ref, new)}
    assert "transaction_id" not in rows and "timestamp" not in rows
    assert rows["amount"]["kind"] == "numeric"
    assert rows["merchant_category"]["kind"] == "categorical"
    assert rows["amount"]["status"] == "major"
    assert rows["channel"]["status"] == "stable"


def test_drift_command_with_a_model(tmp_path):
    runner = CliRunner()
    small = [
        *("-o", "dataset={impl: synthetic, n_rows: 3000, n_entities: 150}"),
        *("-o", "evaluation.bootstrap=0"),
    ]
    trained = runner.invoke(
        app, ["train", "-c", "configs/toy.yaml", *small, "--out-dir", str(tmp_path)]
    )
    assert trained.exit_code == 0, trained.output
    ref, new = tmp_path / "ref.csv", tmp_path / "new.csv"
    make_transactions(n_rows=2000, seed=0).to_csv(ref, index=False)
    make_transactions(n_rows=2000, seed=1, fraud_rate=0.2).to_csv(new, index=False)
    out = tmp_path / "drift"
    result = runner.invoke(
        app,
        ["drift", str(ref), str(new), "--model", str(tmp_path / "toy-hgb"), "--out-dir", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert "| prediction |" in result.output
    assert "| amount_count_24h |" in result.output
    assert (out / "report.md").exists() and (out / "drift.json").exists()
