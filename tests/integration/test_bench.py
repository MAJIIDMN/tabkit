from itertools import pairwise

import pytest
from typer.testing import CliRunner

from tabkit.bench import load_bench, render_bench, run_bench
from tabkit.cli import app

SMALL = {"dataset": {"impl": "synthetic", "n_rows": 4000, "n_entities": 200, "seed": 0}}


@pytest.fixture(scope="module")
def result():
    bench = load_bench("configs/bench.yaml", SMALL)
    bench.candidates = [c for c in bench.candidates if c.name != "hgb"]
    return run_bench(bench)


def test_every_candidate_is_scored_on_every_fold(result):
    assert {c["name"] for c in result["ranking"]} == {"logreg", "isolation_forest"}
    for cand in result["ranking"]:
        tests = [fold["test"] for fold in cand["folds"]]
        assert len(tests) == 3
        assert all(a["to"] < b["from"] for a, b in pairwise(tests))


def test_ranking_follows_the_rank_metric(result):
    means = [c["mean"][result["rank_by"]] for c in result["ranking"]]
    assert means == sorted(means, reverse=True)
    assert [c["rank"] for c in result["ranking"]] == list(range(1, len(means) + 1))


def test_lower_is_better_metrics_rank_ascending():
    bench = load_bench("configs/bench.yaml", {**SMALL, "rank_by": "brier"})
    bench.candidates = [c for c in bench.candidates if c.name != "hgb"]
    bench.cv.folds = 1
    ranking = run_bench(bench)["ranking"]
    assert ranking[0]["mean"]["brier"] <= ranking[-1]["mean"]["brier"]


def test_rendered_table_shows_spread(result):
    text = render_bench(result)
    assert "| 1 |" in text and "±" in text
    assert "rolling_origin" in text


def test_unknown_rank_metric_is_rejected():
    with pytest.raises(ValueError, match="rank_by"):
        load_bench("configs/bench.yaml", {"rank_by": "accuracy"})


def test_bench_command(tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "bench",
            "-c",
            "configs/bench.yaml",
            "-o",
            "dataset={impl: synthetic, n_rows: 3000, n_entities: 150}",
            "-o",
            "cv.folds=2",
            "--out-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "| 1 |" in result.output
    assert (tmp_path / "report.md").exists() and (tmp_path / "bench.json").exists()


def test_candidates_must_share_their_metrics(tmp_path):
    import shutil

    shutil.copy("configs/toy.yaml", tmp_path / "toy.yaml")
    (tmp_path / "bench.yaml").write_text(
        "name: b\nbase: toy.yaml\ncandidates:\n"
        "  - name: a\n"
        "  - name: b\n    override: {metrics: [roc_auc]}\n"
    )
    with pytest.raises(ValueError, match="same metrics"):
        load_bench(tmp_path / "bench.yaml")
