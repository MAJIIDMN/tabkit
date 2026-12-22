"""Benchmark: several candidate pipelines x the folds of one cv stage -> a ranked table."""

from __future__ import annotations

from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tabkit.config import PipelineConfig, deep_merge, load_config
from tabkit.core.registry import CV, StageSpec
from tabkit.metrics import lower_is_better, metric_label
from tabkit.pipeline import fit_and_score, prepare, slice_info
from tabkit.split import check_temporal_order


class Candidate(BaseModel):
    name: str
    config: PipelineConfig


class BenchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    cv: StageSpec = StageSpec(impl="rolling_origin")
    rank_by: str = Field("pr_auc", description="A metric label of the candidates, or `cost`.")
    candidates: list[Candidate] = Field(min_length=1)
    output_dir: Path = Path("runs/bench")

    @model_validator(mode="after")
    def _comparable_candidates(self) -> BenchConfig:
        first = labels(self.candidates[0].config)
        for cand in self.candidates[1:]:
            if labels(cand.config) != first:
                raise ValueError(
                    f"candidate {cand.name!r} must report the same metrics as "
                    f"{self.candidates[0].name!r}: {first}"
                )
        known = ["cost", *first]
        if self.rank_by not in known:
            raise ValueError(f"rank_by {self.rank_by!r} is not one of {known}")
        return self

    def lower_is_better(self) -> bool:
        if self.rank_by == "cost":
            return True
        spec = next(
            s
            for s in self.candidates[0].config.metrics
            if metric_label(s.impl, s.params) == self.rank_by
        )
        return lower_is_better(spec.impl)


def labels(config: PipelineConfig) -> list[str]:
    return [metric_label(spec.impl, spec.params) for spec in config.metrics]


def load_bench(path: str | Path, overrides: dict[str, Any] | None = None) -> BenchConfig:
    """Read a bench YAML. Each candidate is `base` (relative to this file) plus its `override`.

    Override keys that are bench fields (cv, rank_by, ...) change the bench; every other key is
    applied to each candidate's pipeline config.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    overrides = overrides or {}
    bench_keys = set(BenchConfig.model_fields) - {"candidates"}
    data = deep_merge(data, {k: v for k, v in overrides.items() if k in bench_keys})
    shared = {k: v for k, v in overrides.items() if k not in bench_keys}
    base = path.parent / data.pop("base")
    data["candidates"] = [
        {
            "name": cand["name"],
            "config": load_config(
                base, deep_merge(cand.get("override") or {}, {**shared, "name": cand["name"]})
            ),
        }
        for cand in data.get("candidates") or []
    ]
    return BenchConfig.model_validate(data)


def run_bench(bench: BenchConfig) -> dict[str, Any]:
    splitter = CV.create(bench.cv)
    results = []
    for cand in bench.candidates:
        config, schema = cand.config, cand.config.data_schema
        started = perf_counter()
        _, feats = prepare(config)
        folds = []
        for split in splitter.folds(feats.frame, schema):
            if schema.time and splitter.respects_time:
                check_temporal_order(split, schema.time)
            test = fit_and_score(config, feats, split).test
            folds.append(
                {
                    "train": slice_info(split.train, schema.target, schema.time),
                    "test": slice_info(split.test, schema.target, schema.time),
                    "scores": {
                        **test["scores"]["calibrated"],
                        "cost": test["decision"]["chosen"]["total_cost"],
                    },
                }
            )
        names = list(folds[0]["scores"])
        values = {k: [f["scores"][k] for f in folds] for k in names}
        results.append(
            {
                "name": cand.name,
                "model": config.model.impl,
                "calibration": config.calibration.impl,
                "mean": {k: mean(v) for k, v in values.items()},
                "std": {k: stdev(v) if len(v) > 1 else 0.0 for k, v in values.items()},
                "folds": folds,
                "seconds": round(perf_counter() - started, 2),
            }
        )
    ascending = bench.lower_is_better()
    results.sort(key=lambda r: r["mean"][bench.rank_by], reverse=not ascending)
    for rank, r in enumerate(results, 1):
        r["rank"] = rank
    return {
        "name": bench.name,
        "description": bench.description,
        "cv": bench.cv.model_dump(),
        "rank_by": bench.rank_by,
        "lower_is_better": ascending,
        "ranking": results,
    }


def render_bench(result: dict[str, Any]) -> str:
    ranking = result["ranking"]
    names = list(ranking[0]["mean"])
    cv = result["cv"]
    params = ", ".join(f"{k}={v}" for k, v in cv.items() if k != "impl")
    out = [
        f"# Benchmark: {result['name']}\n\n",
        f"{result['description']}\n\n" if result["description"] else "",
        f"Folds: `{cv['impl']}({params})`, {len(ranking[0]['folds'])} per candidate. "
        f"Ranked by mean {result['rank_by']} "
        f"({'lower' if result['lower_is_better'] else 'higher'} is better). "
        "Scores are after calibration, as mean ± standard deviation over folds; cost is the "
        "total cost of the chosen threshold rule on each test fold.\n\n",
    ]
    header = ["rank", "candidate", "model", "calibration", *names, "seconds"]
    out.append("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
    for r in ranking:
        cells = [
            str(r["rank"]),
            r["name"],
            r["model"],
            r["calibration"],
            *[_spread(r["mean"][k], r["std"][k]) for k in names],
            str(r["seconds"]),
        ]
        out.append("| " + " | ".join(cells) + " |\n")
    return "".join(out)


def _spread(m: float, s: float) -> str:
    if abs(m) >= 10:
        return f"{m:.0f} ± {s:.0f}"
    return f"{m:.4f} ± {s:.4f}"
