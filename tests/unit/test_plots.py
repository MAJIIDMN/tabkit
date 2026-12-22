import sys

import pytest

from tabkit.plots import write_plots

METRICS = {
    "name": "demo",
    "test": {
        "reliability": {
            "raw": [
                {"lo": 0.0, "hi": 0.1, "n": 900, "mean_pred": 0.02, "frac_pos": 0.01},
                {"lo": 0.5, "hi": 0.6, "n": 20, "mean_pred": 0.55, "frac_pos": 0.30},
            ],
            "calibrated": [
                {"lo": 0.0, "hi": 0.1, "n": 900, "mean_pred": 0.01, "frac_pos": 0.01},
                {"lo": 0.3, "hi": 0.4, "n": 20, "mean_pred": 0.32, "frac_pos": 0.30},
            ],
        },
        "per_period": [
            {"period": "2024-05-01", "rows": 100, "positives": 3, "pr_auc": 0.6},
            {"period": "2024-06-01", "rows": 100, "positives": 0, "pr_auc": None},
        ],
    },
}


def test_writes_reliability_and_stability_pngs(tmp_path):
    pytest.importorskip("matplotlib")
    paths = write_plots(METRICS, tmp_path)
    assert [p.name for p in paths] == ["reliability.png", "stability.png"]
    for p in paths:
        assert p.read_bytes()[:4] == b"\x89PNG"


def test_missing_matplotlib_names_the_extra(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match="--extra plots"):
        write_plots(METRICS, tmp_path)


def test_plots_flag_embeds_figures_in_the_report(tmp_path):
    pytest.importorskip("matplotlib")
    from tabkit.config import load_config
    from tabkit.pipeline import run
    from tabkit.report import write_run

    config = load_config(
        "configs/toy.yaml",
        {
            "dataset": {"impl": "synthetic", "n_rows": 3000, "n_entities": 150},
            "model": {"max_iter": 30},
            "evaluation": {"bootstrap": 0},
            "explain": {"impl": "none"},
            "plots": True,
        },
    )
    report = (write_run(run(config), tmp_path) / "report.md").read_text()
    assert "![reliability](reliability.png)" in report
    assert (tmp_path / "stability.png").exists()
