import pytest
from pydantic import ValidationError

from tabkit.config import load_config, parse_overrides
from tabkit.core.schema import DataSchema

BASE = """
name: base
dataset: {impl: synthetic, n_rows: 500}
schema: {target: y, time: t, numeric: [a]}
model: {impl: logreg, C: 0.5}
metrics: [pr_auc, {impl: recall_at_fpr, fpr: 0.05}]
"""


def test_extends_merges_and_impl_swap_replaces(tmp_path):
    (tmp_path / "base.yaml").write_text(BASE)
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\nname: child\nmodel: {impl: hgb, max_iter: 10}\ndataset: {n_rows: 900}\n"
    )
    cfg = load_config(tmp_path / "child.yaml", parse_overrides(["evaluation.costs.fn=250"]))
    assert cfg.name == "child"
    assert cfg.model.impl == "hgb" and cfg.model.params == {"max_iter": 10}
    assert cfg.dataset.params == {"n_rows": 900}
    assert cfg.evaluation.costs.fn == 250
    assert [m.impl for m in cfg.metrics] == ["pr_auc", "recall_at_fpr"]
    assert cfg.metrics[1].params == {"fpr": 0.05}
    assert cfg.data_schema.time == "t"


def test_unknown_top_level_key_is_rejected(tmp_path):
    (tmp_path / "c.yaml").write_text(BASE + "modle: {impl: hgb}\n")
    with pytest.raises(ValidationError):
        load_config(tmp_path / "c.yaml")


def test_override_must_have_equals():
    with pytest.raises(ValueError, match="key.path=value"):
        parse_overrides(["oops"])


def test_schema_rejects_duplicates_and_empty_features():
    with pytest.raises(ValidationError, match="more than once"):
        DataSchema(target="y", numeric=["y"])
    with pytest.raises(ValidationError, match="at least one"):
        DataSchema(target="y")


def test_metric_labels_carry_their_params_and_must_be_distinct(tmp_path):
    from tabkit.metrics import metric_label

    assert metric_label("ece", {"bins": 20}) == "ece@20"
    assert metric_label("pr_auc", {}) == "pr_auc"
    (tmp_path / "base.yaml").write_text(BASE)
    with pytest.raises(ValidationError, match="recall_at_fpr"):
        load_config(tmp_path / "base.yaml", {"metrics": ["recall_at_fpr", "recall_at_fpr"]})
