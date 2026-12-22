"""Report stage: Markdown run report, model card, metrics.json and the saved model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import yaml

from tabkit.pipeline import RunResult


def _f(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if value.is_integer() and abs(value) >= 10:
            return str(int(value))
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_f(v) for v in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _spec(spec: dict[str, Any]) -> str:
    params = ", ".join(f"{k}={v}" for k, v in spec.items() if k != "impl")
    return f"{spec['impl']}({params})" if params else spec["impl"]


def _interval(pair: list[float] | None, digits: int = 4) -> str:
    return f"{pair[0]:.{digits}f} to {pair[1]:.{digits}f}" if pair else "n/a"


def cost_saving(test: dict[str, Any]) -> float | None:
    """Relative cost reduction of the chosen rule versus 0.5 on raw scores."""
    base = test["decision"]["raw_0_5"]["total_cost"]
    chosen = test["decision"]["chosen"]["total_cost"]
    return (base - chosen) / base if base else None


def _tidy(text: str) -> str:
    """One blank line around headings and tables, none piled up."""
    text = re.sub(r"\n*(\n#+ )", r"\n\1", text)
    text = re.sub(r"(\n#+ [^\n]*\n)\n*", r"\1\n", text)
    text = re.sub(r"([^|\n]\n)(\|)", r"\1\n\2", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def render_report(mx: dict[str, Any], figures: list[str] | None = None) -> str:
    d, s, t, p = mx["data"], mx["split"], mx["test"], mx["pipeline"]
    out = [f"\n# Run report: {mx['name']}\n"]
    if mx["description"]:
        out.append(f"{mx['description']}\n\n")
    out.append(
        f"Pipeline: features `{_spec(p['features'])}`, model `{_spec(p['model'])}`, imbalance "
        f"`{_spec(p['imbalance'])}`, calibration `{_spec(p['calibration'])}`, threshold "
        f"`{_spec(p['threshold'])}`. Run time {mx['seconds']} s.\n"
    )
    out.append("## Data\n")
    out.append(
        f"{d['rows']} rows, {d['positives']} positives ({d['positive_rate']:.2%}), "
        f"data hash `{d['hash']}`.\n"
    )
    out.append(f"## Split (`{s['impl']}`)\n")
    rows = [
        [name, s[name]["rows"], s[name]["positives"], s[name].get("from"), s[name].get("to")]
        for name in ["train", "calibration", "test"]
    ]
    out.append(_table(["slice", "rows", "positives", "from", "to"], rows))
    notes = list(s["notes"])
    if s["train"].get("fitted_rows", s["train"]["rows"]) < s["train"]["rows"]:
        notes.append(f"imbalance kept {s['train']['fitted_rows']} training rows for fitting")
    out += [f"\n> {note}\n" for note in notes]

    out.append("\n## Scores on the test slice\n")
    raw, cal = t["scores"]["raw"], t["scores"]["calibrated"]
    ci = t.get("intervals", {})
    if ci:
        rows = [[k, raw[k], cal[k], _interval(ci.get(k))] for k in raw]
        out.append(_table(["metric", "raw", "calibrated", "calibrated 95% interval"], rows))
    else:
        out.append(_table(["metric", "raw", "calibrated"], [[k, raw[k], cal[k]] for k in raw]))

    out.append("\n## Decision on the test slice\n")
    out.append(
        f"Rule: {t['decision']['rule']}, chosen on the calibration slice. Costs per row: "
        + ", ".join(f"{k}={v:g}" for k, v in mx["costs"].items())
        + ".\n\n"
    )
    header = ["rule", "flagged", "TP", "FP", "FN", "precision", "recall", "total cost"]
    rows = []
    for label, key in [("chosen rule", "chosen"), ("0.5 on raw scores", "raw_0_5")]:
        r = t["decision"][key]
        rows.append(
            [
                label,
                r["flagged"],
                r["tp"],
                r["fp"],
                r["fn"],
                r["precision"],
                r["recall"],
                r["total_cost"],
            ]
        )
    out.append(_table(header, rows))
    if "total_cost" in ci:
        out.append(f"\nChosen rule's total cost, 95% interval: {_interval(ci['total_cost'], 0)}.\n")
    saving = cost_saving(t)
    if saving is not None:
        out.append(f"\nCost change versus 0.5 on raw scores: {-saving:+.1%}.\n")

    if "capacity" in t:
        c = t["capacity"]
        out.append(f"\n## Review capacity: top {c['n']} per {c['period']}\n")
        out.append(
            f"Over {c['periods']} periods: precision@{c['n']} {c['precision_at_n']:.3f}, "
            f"share of positives caught {c['recall_at_n']:.3f}.\n"
        )

    out.append("\n## Reliability on the test slice\n")
    for key in ["raw", "calibrated"]:
        out.append(f"\n{key.capitalize()} scores:\n\n")
        rows = [
            [f"{r['lo']:.1f}-{r['hi']:.1f}", r["n"], r["mean_pred"], r["frac_pos"]]
            for r in t["reliability"][key]
        ]
        out.append(_table(["bin", "rows", "mean predicted", "observed rate"], rows))

    if "per_period" in t:
        out.append("\n## Stability over time (calibrated PR-AUC)\n")
        rows = [[r["period"], r["rows"], r["positives"], r["pr_auc"]] for r in t["per_period"]]
        out.append(_table(["period start", "rows", "positives", "PR-AUC"], rows))

    if "explain" in mx:
        out.append(_explanations(mx["explain"]))

    if figures:
        out.append("\n## Figures\n\n" + "\n\n".join(f"![{Path(f).stem}]({f})" for f in figures))
        out.append("\n")

    f = mx["features"]
    out.append(
        f"\n## Features\n\nCategorical: {', '.join(f['categorical']) or 'none'}.\n"
        f"Numeric: {', '.join(f['numeric'])}.\n"
    )
    return _tidy("".join(out))


def _explanations(ex: dict[str, Any]) -> str:
    out = [f"\n## Explanations\n\nMethod: {ex['method']}.\n\n"]
    if any(r["std"] is not None for r in ex["importance"]):
        rows = [[r["feature"], r["mean"], r["std"]] for r in ex["importance"]]
        out.append(_table(["feature", "importance", "std"], rows))
    else:
        out.append(
            _table(["feature", "importance"], [[r["feature"], r["mean"]] for r in ex["importance"]])
        )
    if ex.get("rows"):
        out.append("\nHighest-scored test rows, largest contributions:\n\n")
        rows = [
            [
                r["row"],
                r["score"],
                ", ".join(f"{t['feature']} {t['contribution']:+.2f}" for t in r["top"]),
            ]
            for r in ex["rows"]
        ]
        out.append(_table(["row", "raw score", "top contributions (log-odds)"], rows))
    return "".join(out)


def render_model_card(mx: dict[str, Any]) -> str:
    """Fills the portfolio MODEL_CARD template (section order kept)."""
    d, s, t, p = mx["data"], mx["split"], mx["test"], mx["pipeline"]
    raw, cal = t["scores"]["raw"], t["scores"]["calibrated"]
    chosen, naive = t["decision"]["chosen"], t["decision"]["raw_0_5"]
    rows = [[k, raw[k], cal[k], "raw vs calibrated scores"] for k in raw]
    rows.append(
        [
            "total cost",
            naive["total_cost"],
            chosen["total_cost"],
            f"0.5 on raw scores vs {t['decision']['rule']}",
        ]
    )
    if "pr_auc" in raw:
        rows.insert(0, ["PR-AUC of a no-skill model", d["positive_rate"], None, "= positive rate"])
    return f"""# Model Card: {mx["name"]}

## Summary
- **Base model:** none (trained from scratch)
- **Method:** {_spec(p["model"])} with imbalance `{_spec(p["imbalance"])}`, calibration `{_spec(p["calibration"])}`, threshold `{_spec(p["threshold"])}`
- **Task:** binary classification of tabular rows, scored as P(positive)
- **Languages:** not applicable (tabular data)
- **License:** MIT (code); the data license is that of the dataset below

## Training data
Dataset `{_spec(d["dataset"])}`: {d["rows"]} rows, {d["positives"]} positives ({d["positive_rate"]:.2%}), hash `{d["hash"]}`.
Split `{s["impl"]}`: train {s["train"]["rows"]} rows ({s["train"].get("from", "n/a")} to {s["train"].get("to", "n/a")}), calibration {s["calibration"]["rows"]}, test {s["test"]["rows"]} ({s["test"].get("from", "n/a")} to {s["test"].get("to", "n/a")}).
Features: {len(mx["features"]["numeric"])} numeric, {len(mx["features"]["categorical"])} categorical (feature stage `{_spec(p["features"])}`).

## Training procedure
Model params: `{_spec(p["model"])}`. Preprocessing is fit on the training slice; calibration and the threshold on the calibration slice. CPU only; run time {mx["seconds"]} s for the whole pipeline.

## Evaluation
{_table(["Benchmark", "Base model", "This model", "Notes"], rows)}
All rows are measured on the test slice, which is later in time than training and calibration when the split is temporal.

## Intended use
Ranking and flagging rows for review under the cost matrix {mx["costs"]}, on data drawn from the same process as the training data.

## Out-of-scope use
Automated decisions about people without human review; data from another period, market or population without re-validation; any use where the cost matrix above does not reflect real costs.

## Limitations & risks
- Metrics come from one holdout slice; report.md gives bootstrap 95% intervals when `evaluation.bootstrap` is on, which cover row sampling but not a change of period.
- Quality can drift after the training period (see the per-period table in report.md).
- When the dataset is the synthetic toy set, every number is a pipeline smoke test, not evidence about real data.

## How to use
```python
from tabkit.versions import load_bundle

scored = load_bundle("path/to/this/folder").score(frame)  # id, score, flag per row
```
Or from the shell: `tabkit score path/to/this/folder rows.csv --out scores.csv`.
"""


def write_run(result: RunResult, out_dir: Path) -> Path:
    """Write metrics.json, report.md, model_card.md, config.yaml, model.joblib (and PNGs) to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2) + "\n")
    figures = []
    if result.config.plots:
        from tabkit.plots import write_plots

        figures = [p.name for p in write_plots(result.metrics, out_dir)]
    (out_dir / "report.md").write_text(render_report(result.metrics, figures))
    (out_dir / "model_card.md").write_text(render_model_card(result.metrics))
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(result.config.model_dump(mode="json", by_alias=True), sort_keys=False)
    )
    joblib.dump(
        {
            "model": result.model,
            "calibrator": result.calibrator,
            "rule": result.rule,
            "columns": result.columns,
        },
        out_dir / "model.joblib",
    )
    return out_dir


def render_comparison(runs: list[dict[str, Any]]) -> str:
    labels = list(runs[0]["test"]["scores"]["calibrated"])
    header = ["run", "model", "calibration", *labels, "cost (rule)", "cost (0.5 raw)", "seconds"]
    rows = []
    for mx in runs:
        t, cal = mx["test"], mx["test"]["scores"]["calibrated"]
        rows.append(
            [
                mx["name"],
                mx["pipeline"]["model"]["impl"],
                mx["pipeline"]["calibration"]["impl"],
                *[cal.get(k) for k in labels],
                t["decision"]["chosen"]["total_cost"],
                t["decision"]["raw_0_5"]["total_cost"],
                str(mx["seconds"]),
            ]
        )
    out = ["# Comparison on the test slice\n\n", "Scores are after calibration.\n\n"]
    out.append(_table(header, rows))
    if any("brier" in mx["test"]["scores"]["raw"] for mx in runs):
        out.append("\nBrier score before and after calibration:\n\n")
        rows = [
            [
                mx["name"],
                mx["test"]["scores"]["raw"].get("brier"),
                mx["test"]["scores"]["calibrated"].get("brier"),
            ]
            for mx in runs
        ]
        out.append(_table(["run", "raw", "calibrated"], rows))
    return "".join(out)
