import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from tabkit.cli import app
from tabkit.config import load_config
from tabkit.data.synthetic import make_transactions
from tabkit.pipeline import run
from tabkit.registry import load_bundle, save_version

SMALL = {
    "dataset": {"impl": "synthetic", "n_rows": 3000, "n_entities": 150, "seed": 0},
    "model": {"max_iter": 40},
    "evaluation": {"bootstrap": 0},
    "explain": {"impl": "none"},
}


@pytest.fixture(scope="module")
def result():
    return run(load_config("configs/toy.yaml", SMALL))


def test_each_save_is_a_new_version(result, tmp_path):
    first, second = save_version(result, tmp_path), save_version(result, tmp_path)
    assert (first.name, second.name) == ("v1", "v2")
    assert load_bundle(tmp_path / "toy-hgb").path == second
    assert load_bundle(first).path == first
    manifest = json.loads((second / "manifest.json").read_text())
    assert manifest["version"] == 2
    assert manifest["data_hash"] == result.metrics["data"]["hash"]


def test_bundle_scores_rows_without_labels(result, tmp_path):
    bundle = load_bundle(save_version(result, tmp_path))
    fresh = make_transactions(n_rows=500, seed=9).drop(columns="is_fraud")
    scored = bundle.score(fresh)
    assert list(scored.columns) == ["transaction_id", "score", "flag"]
    assert len(scored) == 500
    assert scored.score.between(0, 1).all()
    assert scored.flag.dtype == bool


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="tabkit train"):
        load_bundle(tmp_path / "nothing")


def test_library_version_mismatch_warns(result, tmp_path):
    path = save_version(result, tmp_path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["versions"]["scikit-learn"] = "0.0.1"
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="scikit-learn"):
        load_bundle(path)


def test_train_then_score_from_the_command_line(tmp_path):
    runner = CliRunner()
    overrides = [
        *("-o", "dataset={impl: synthetic, n_rows: 3000, n_entities: 150}"),
        *("-o", "evaluation.bootstrap=0"),
    ]
    trained = runner.invoke(
        app, ["train", "-c", "configs/toy.yaml", *overrides, "--out-dir", str(tmp_path)]
    )
    assert trained.exit_code == 0, trained.output
    assert "toy-hgb/v1" in trained.output
    batch = tmp_path / "batch.csv"
    make_transactions(n_rows=400, seed=3).to_csv(batch, index=False)
    out = tmp_path / "scores.csv"
    scored = runner.invoke(app, ["score", str(tmp_path / "toy-hgb"), str(batch), "--out", str(out)])
    assert scored.exit_code == 0, scored.output
    assert "scored 400 rows" in scored.output
    assert len(pd.read_csv(out)) == 400
