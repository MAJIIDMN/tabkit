"""Optional PNG figures for a run (`plots: true` in the config, needs the `plots` extra)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

RAW, CALIBRATED = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("plots need matplotlib: uv sync --extra plots") from e
    return plt


def _style(ax, xlabel: str, ylabel: str) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def write_plots(metrics: dict[str, Any], out_dir: Path) -> list[Path]:
    """Reliability diagram (raw vs calibrated) and, with a time column, PR-AUC per period."""
    plt = _pyplot()
    out_dir = Path(out_dir)
    t, written = metrics["test"], []

    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1)
    ax.text(0.62, 0.56, "perfect calibration", color=MUTED, fontsize=8, rotation=38)
    for key, color, label in [("raw", RAW, "raw"), ("calibrated", CALIBRATED, "calibrated")]:
        rows = t["reliability"][key]
        ax.plot(
            [r["mean_pred"] for r in rows],
            [r["frac_pos"] for r in rows],
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            label=label,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "mean predicted probability (per bin)", "observed positive rate")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    ax.set_title(f"Reliability on the test slice: {metrics['name']}", color=INK, fontsize=10)
    fig.tight_layout()
    written.append(out_dir / "reliability.png")
    fig.savefig(written[-1])
    plt.close(fig)

    periods = [r for r in t.get("per_period", []) if r["pr_auc"] is not None]
    if periods:
        fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
        xs = list(range(len(periods)))
        ax.plot(
            xs,
            [r["pr_auc"] for r in periods],
            color=CALIBRATED,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
        )
        ax.set_xticks(xs, [r["period"] for r in periods])
        ax.set_ylim(0, 1)
        _style(ax, "period start", "PR-AUC (calibrated scores)")
        ax.set_title("Test PR-AUC per period", color=INK, fontsize=10)
        fig.tight_layout()
        written.append(out_dir / "stability.png")
        fig.savefig(written[-1])
        plt.close(fig)
    return written
