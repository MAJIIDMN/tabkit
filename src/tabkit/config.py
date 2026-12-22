"""Pipeline configuration, loaded from YAML.

Relative paths inside a config (dataset file, output dir) resolve against the working directory, so
`make` targets and the CLI behave the same from the repo root.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tabkit.core.registry import StageSpec
from tabkit.core.schema import DataSchema


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CostMatrix(_Strict):
    """Cost of each outcome for one row, in any currency unit."""

    fn: float = Field(100.0, ge=0, description="Missed positive (e.g. fraud loss).")
    fp: float = Field(5.0, ge=0, description="False alarm (e.g. review cost, declined customer).")
    tp: float = Field(0.0, ge=0, description="Caught positive (e.g. review cost).")
    tn: float = Field(0.0, ge=0)


class Capacity(_Strict):
    n: int = Field(10, ge=1, description="Rows the team can act on per period.")
    period: str = Field("1D", description="pandas frequency string, e.g. 1D or 1W.")


class EvaluationConfig(_Strict):
    costs: CostMatrix = CostMatrix()
    capacity: Capacity = Capacity()
    reliability_bins: int = Field(10, ge=2)
    stability_period: str = Field("MS", description="pandas frequency for per-period PR-AUC.")
    bootstrap: int = Field(
        200, ge=0, description="Resamples for 95% intervals on test metrics; 0 turns them off."
    )


DEFAULT_METRICS = ["pr_auc", "roc_auc", "recall_at_fpr", "brier", "log_loss"]


class PipelineConfig(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    description: str = ""
    seed: int = 0
    plugins: list[str] = Field(
        default_factory=list,
        description="Modules imported first, so project-specific stages can register themselves.",
    )
    dataset: StageSpec
    data_schema: DataSchema = Field(alias="schema")
    features: StageSpec = StageSpec(impl="none")
    split: StageSpec = StageSpec(impl="temporal_holdout")
    imbalance: StageSpec = StageSpec(impl="none")
    model: StageSpec
    calibration: StageSpec = StageSpec(impl="none")
    threshold: StageSpec = StageSpec(impl="cost")
    explain: StageSpec = StageSpec(impl="none")
    metrics: list[StageSpec] = Field(
        default_factory=lambda: [StageSpec(impl=m) for m in DEFAULT_METRICS]
    )
    evaluation: EvaluationConfig = EvaluationConfig()
    output_dir: Path = Path("runs")
    plots: bool = Field(False, description="Write reliability and stability PNGs (extra `plots`).")

    @field_validator("plugins")
    @classmethod
    def _import_plugins(cls, modules: list[str]) -> list[str]:
        for module in modules:
            try:
                importlib.import_module(module)
            except ImportError as e:
                raise ValueError(f"Cannot import plugin {module!r}: {e}") from e
        return modules

    @field_validator("metrics", mode="before")
    @classmethod
    def _metric_names(cls, items: list[Any]) -> list[Any]:
        return [{"impl": m} if isinstance(m, str) else m for m in items]

    @field_validator("metrics")
    @classmethod
    def _distinct_labels(cls, specs: list[StageSpec]) -> list[StageSpec]:
        from tabkit.metrics import metric_label

        labels = [metric_label(s.impl, s.params) for s in specs]
        dupes = sorted({x for x in labels if labels.count(x) > 1})
        if dupes:
            raise ValueError(f"metrics would report under the same name twice: {dupes}")
        return specs


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """`a.b=1` -> {"a": {"b": 1}}. Values are parsed as YAML scalars."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like key.path=value")
        dotted, raw = item.split("=", 1)
        node = out
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return out


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        current = merged.get(key)
        swaps_impl = (
            isinstance(value, dict)
            and isinstance(current, dict)
            and value.get("impl", current.get("impl")) != current.get("impl")
        )
        if isinstance(value, dict) and isinstance(current, dict) and not swaps_impl:
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> PipelineConfig:
    """Load YAML; `extends: other.yaml` (relative to this file) is deep-merged underneath.

    A mapping that names a different `impl` than its parent replaces it instead of merging, so the
    parent's params do not leak into another implementation.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    parent = data.pop("extends", None)
    if parent:
        base = yaml.safe_load((path.parent / parent).read_text()) or {}
        base.pop("extends", None)
        data = deep_merge(base, data)
    return PipelineConfig.model_validate(deep_merge(data, overrides or {}))
