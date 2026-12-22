"""`tabkit` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tabkit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Pipeline config YAML.")]
OverrideOpt = Annotated[
    list[str] | None, typer.Option("--override", "-o", help="key.path=value, repeatable.")
]
data_app = typer.Typer(no_args_is_help=True, help="Create datasets.")
app.add_typer(data_app, name="data")


@app.callback()
def main() -> None:
    """Train, calibrate, threshold and report tabular models with honest defaults."""


@app.command()
def stages() -> None:
    """List every registered implementation per stage."""
    for kind, registry in REGISTRIES.items():
        typer.echo(f"{kind}:")
        for name in registry.names():
            typer.echo(f"  {name:<18} {registry.describe(name)}")


@data_app.command("make-toy")
def make_toy(
    out: Annotated[Path, typer.Option(help="CSV path to write.")] = Path(
        "data/toy/transactions.csv"
    ),
    rows: Annotated[int, typer.Option(help="Number of rows.")] = 20_000,
    fraud_rate: Annotated[float, typer.Option(help="Share of positive rows.")] = 0.015,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    start: Annotated[str, typer.Option(help="First day, YYYY-MM-DD.")] = "2024-01-01",
    days: Annotated[int, typer.Option(help="Length of the period in days.")] = 180,
) -> None:
    """Write the seeded fraud-like toy transactions to OUT."""
    from tabkit.data.synthetic import make_transactions

    frame = make_transactions(n_rows=rows, fraud_rate=fraud_rate, seed=seed, start=start, days=days)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    typer.echo(
        f"wrote {out}: {len(frame)} rows, {int(frame['is_fraud'].sum())} positives "
        f"({frame['is_fraud'].mean():.2%}), {frame['timestamp'].min()} .. {frame['timestamp'].max()}"
    )


def _run(config_path: Path, override: list[str] | None):
    from tabkit.config import load_config, parse_overrides
    from tabkit.pipeline import run

    return run(load_config(config_path, parse_overrides(override)))


@app.command()
def train(
    config: ConfigOpt,
    override: OverrideOpt = None,
    out_dir: Annotated[
        Path | None, typer.Option(help="Parent folder for the run (default: output_dir).")
    ] = None,
    mlflow: Annotated[
        bool, typer.Option(help="Also log the run to MLflow (needs the mlflow extra).")
    ] = False,
) -> None:
    """Fit CONFIG and save it as a new version folder: report, model card, metrics and model."""
    from tabkit.registry import save_version
    from tabkit.report import cost_saving

    result = _run(config, override)
    target = save_version(result, out_dir or result.config.output_dir)
    t = result.metrics["test"]
    cal = t["scores"]["calibrated"]
    typer.echo(", ".join(f"{k} {v:.4f}" for k, v in cal.items()))
    saving = cost_saving(t)
    typer.echo(
        f"{t['decision']['rule']}: cost {t['decision']['chosen']['total_cost']:g} vs "
        f"{t['decision']['raw_0_5']['total_cost']:g} at 0.5 on raw scores"
        + (f" ({-saving:+.1%})" if saving is not None else "")
    )
    typer.echo(f"wrote {target}/")
    if mlflow:
        from tabkit.tracking import log_to_mlflow

        log_to_mlflow(result.metrics, target)
        typer.echo("logged the run to MLflow")


@app.command("eval")
def evaluate(
    config: Annotated[
        list[Path], typer.Option("--config", "-c", help="Repeatable; the first is the baseline.")
    ],
    override: OverrideOpt = None,
    out_dir: Annotated[Path, typer.Option(help="Where runs and the comparison go.")] = Path(
        "runs/eval"
    ),
) -> None:
    """Run each CONFIG on its temporal holdout and write a comparison table."""
    import json

    from tabkit.report import render_comparison, write_run

    runs = []
    for path in config:
        result = _run(path, override)
        write_run(result, out_dir / result.config.name)
        runs.append(result.metrics)
    text = render_comparison(runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(text)
    (out_dir / "summary.json").write_text(json.dumps(runs, indent=2) + "\n")
    typer.echo(text, nl=False)
    typer.echo(f"wrote {out_dir / 'report.md'}")


@app.command()
def bench(
    config: ConfigOpt,
    override: OverrideOpt = None,
    out_dir: Annotated[
        Path | None, typer.Option(help="Where the ranking goes (default: output_dir).")
    ] = None,
) -> None:
    """Score every candidate of a bench CONFIG on each cv fold and rank them."""
    import json

    from tabkit.bench import load_bench, render_bench, run_bench
    from tabkit.config import parse_overrides

    spec = load_bench(config, parse_overrides(override))
    result = run_bench(spec)
    text = render_bench(result)
    target = out_dir or spec.output_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.md").write_text(text)
    (target / "bench.json").write_text(json.dumps(result, indent=2) + "\n")
    typer.echo(text, nl=False)
    typer.echo(f"wrote {target / 'report.md'}")


@app.command()
def score(
    model_dir: Annotated[Path, typer.Argument(help="A version folder or a model-name folder.")],
    input_csv: Annotated[Path, typer.Argument(help="Rows to score; the target may be absent.")],
    out: Annotated[Path, typer.Option(help="CSV to write.")] = Path("runs/scores.csv"),
) -> None:
    """Score INPUT_CSV with a saved model: id, calibrated score and the rule's flag per row."""
    import pandas as pd

    from tabkit.registry import load_bundle

    bundle = load_bundle(model_dir)
    scored = bundle.score(pd.read_csv(input_csv))
    out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out, index=False)
    typer.echo(
        f"scored {len(scored)} rows with {bundle.path}: flagged {int(scored['flag'].sum())} "
        f"({bundle.parts['rule'].describe()}); wrote {out}"
    )


@app.command()
def drift(
    reference: Annotated[Path, typer.Argument(help="CSV the model was trained or validated on.")],
    new: Annotated[Path, typer.Argument(help="CSV of the new batch.")],
    model: Annotated[
        Path | None,
        typer.Option(help="Model folder: use its features and add the score's PSI."),
    ] = None,
    bins: Annotated[int, typer.Option(help="Quantile bins for numeric columns.")] = 10,
    out_dir: Annotated[Path, typer.Option(help="Where the drift report goes.")] = Path(
        "runs/drift"
    ),
) -> None:
    """PSI per feature (and for the model's scores) between REFERENCE and NEW."""
    import json

    import pandas as pd

    from tabkit.monitor import drift_table, psi, render_drift, status

    ref_frame, new_frame = pd.read_csv(reference), pd.read_csv(new)
    if model is None:
        rows = drift_table(ref_frame, new_frame, bins=bins)
    else:
        from tabkit.registry import load_bundle

        bundle = load_bundle(model)
        ref_feats, new_feats = bundle.features(ref_frame), bundle.features(new_frame)
        rows = drift_table(
            ref_feats.frame, new_feats.frame, ref_feats.numeric, ref_feats.categorical, bins
        )
        value = psi(bundle.score(ref_frame)["score"], bundle.score(new_frame)["score"], bins)
        rows.insert(
            0, {"column": "prediction", "kind": "score", "psi": value, "status": status(value)}
        )
    text = render_drift(rows, len(ref_frame), len(new_frame))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(text)
    (out_dir / "drift.json").write_text(json.dumps(rows, indent=2) + "\n")
    typer.echo(text, nl=False)
    typer.echo(f"wrote {out_dir / 'report.md'}")


@app.command()
def serve(
    model_dir: Annotated[Path, typer.Argument(help="A version folder or a model-name folder.")],
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """Serve POST /score for a saved model (needs the `api` extra)."""
    try:
        import uvicorn

        from tabkit.api import create_app
    except ImportError as e:
        raise typer.BadParameter("install the api extra: uv sync --extra api") from e
    uvicorn.run(create_app(model_dir), host=host, port=port)
