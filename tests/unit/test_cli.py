from typer.testing import CliRunner

from tabkit.cli import app

runner = CliRunner()


def test_stages_lists_every_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ["dataset:", "features:", "split:", "model:", "calibration:", "threshold:"]:
        assert kind in result.output


def test_make_toy_writes_csv(tmp_path):
    out = tmp_path / "toy.csv"
    result = runner.invoke(app, ["data", "make-toy", "--out", str(out), "--rows", "1000"])
    assert result.exit_code == 0, result.output
    assert "1000 rows, 15 positives" in result.output
    assert out.exists()


SMALL = [
    "-o",
    "dataset={impl: synthetic, n_rows: 3000, n_entities: 150}",
    "-o",
    "model.max_iter=40",
    "-o",
    "evaluation.bootstrap=0",
]


def test_train_writes_run_folder(tmp_path):
    result = runner.invoke(
        app, ["train", "-c", "configs/toy.yaml", *SMALL, "--out-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "cost-minimising threshold" in result.output
    for name in ["report.md", "model_card.md", "metrics.json", "model.joblib", "config.yaml"]:
        assert (tmp_path / "toy-hgb" / "v1" / name).exists()


def test_eval_compares_configs(tmp_path):
    result = runner.invoke(
        app,
        [
            "eval",
            "-c",
            "configs/toy.yaml",
            "-c",
            "configs/capacity.yaml",
            *SMALL,
            "--out-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "| toy-hgb |" in result.output and "| toy-hgb-capacity |" in result.output
    assert (tmp_path / "report.md").exists() and (tmp_path / "summary.json").exists()
