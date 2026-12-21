"""`tabkit` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tabkit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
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
) -> None:
    """Write the seeded fraud-like toy transactions to OUT."""
    from tabkit.data.synthetic import make_transactions

    frame = make_transactions(n_rows=rows, fraud_rate=fraud_rate, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    typer.echo(
        f"wrote {out}: {len(frame)} rows, {int(frame['is_fraud'].sum())} positives "
        f"({frame['is_fraud'].mean():.2%}), {frame['timestamp'].min()} .. {frame['timestamp'].max()}"
    )
