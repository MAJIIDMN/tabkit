from typer.testing import CliRunner

from tabkit.cli import app

runner = CliRunner()


def test_stages_lists_every_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ["dataset:", "features:", "split:", "model:", "calibration:", "threshold:"]:
        assert kind in result.output
