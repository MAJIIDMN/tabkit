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
