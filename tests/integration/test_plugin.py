from tabkit.config import load_config
from tabkit.pipeline import run


def test_plugin_model_runs_through_the_pipeline():
    cfg = load_config(
        "configs/toy.yaml",
        {
            "plugins": ["tests.plugin_example"],
            "dataset": {"impl": "synthetic", "n_rows": 3000, "n_entities": 150},
            "model": {"impl": "extra_trees", "n_estimators": 30},
        },
    )
    mx = run(cfg).metrics
    assert mx["pipeline"]["model"]["impl"] == "extra_trees"
    assert mx["test"]["scores"]["raw"]["pr_auc"] > mx["data"]["positive_rate"]
