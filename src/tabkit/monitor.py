"""Monitor stage: population stability index (PSI) per feature and for the model's scores."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-4
MAX_CATEGORIES = 50
# Common rule of thumb for PSI: below 0.1 stable, 0.1-0.25 worth a look, above 0.25 a real shift.
BANDS = [(0.1, "stable"), (0.25, "moderate")]


def _psi(ref_share: np.ndarray, new_share: np.ndarray) -> float:
    p, q = np.clip(ref_share, EPS, None), np.clip(new_share, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """PSI over quantile bins of the reference; missing values form their own bin."""
    ref, new = np.asarray(ref, dtype=float), np.asarray(new, dtype=float)
    ref_ok, new_ok = ref[~np.isnan(ref)], new[~np.isnan(new)]
    edges = np.unique(np.quantile(ref_ok, np.linspace(0, 1, bins + 1)[1:-1])) if len(ref_ok) else []

    def shares(values: np.ndarray, finite: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.searchsorted(edges, finite, side="left"), minlength=len(edges) + 1)
        return np.append(counts, len(values) - len(finite)) / max(len(values), 1)

    return _psi(shares(ref, ref_ok), shares(new, new_ok))


def psi_categorical(ref: pd.Series, new: pd.Series) -> float:
    """PSI over categories; a category unseen in the reference counts as a shift."""
    ref_share = ref.astype(object).fillna("__missing__").value_counts(normalize=True)
    new_share = new.astype(object).fillna("__missing__").value_counts(normalize=True)
    cats = ref_share.index.union(new_share.index)
    return _psi(
        ref_share.reindex(cats, fill_value=0).to_numpy(),
        new_share.reindex(cats, fill_value=0).to_numpy(),
    )


def status(value: float) -> str:
    return next((label for limit, label in BANDS if value < limit), "major")


def infer_columns(ref: pd.DataFrame, new: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Numeric dtypes are numeric; text columns with few distinct values are categorical.

    Ids, timestamps and other high-cardinality text columns are left out.
    """
    shared = [c for c in ref.columns if c in new.columns]
    numeric = [c for c in shared if pd.api.types.is_numeric_dtype(ref[c])]
    categorical = [c for c in shared if c not in numeric and ref[c].nunique() <= MAX_CATEGORIES]
    return numeric, categorical


def drift_table(
    ref: pd.DataFrame,
    new: pd.DataFrame,
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    bins: int = 10,
) -> list[dict[str, Any]]:
    """One row per column, largest PSI first. Columns are inferred when none are given."""
    if numeric is None and categorical is None:
        numeric, categorical = infer_columns(ref, new)
    rows = [
        {"column": c, "kind": "numeric", "psi": psi(ref[c], new[c], bins)} for c in numeric or []
    ]
    rows += [
        {"column": c, "kind": "categorical", "psi": psi_categorical(ref[c], new[c])}
        for c in categorical or []
    ]
    for row in rows:
        row["status"] = status(row["psi"])
    return sorted(rows, key=lambda r: r["psi"], reverse=True)


def render_drift(rows: list[dict[str, Any]], ref_rows: int, new_rows: int) -> str:
    out = [
        "# Drift report\n\n",
        f"Reference {ref_rows} rows, new batch {new_rows} rows. PSI bands: below 0.1 stable, "
        "0.1-0.25 moderate, above 0.25 major.\n\n",
        "| column | kind | PSI | status |\n|---|---|---|---|\n",
    ]
    out += [f"| {r['column']} | {r['kind']} | {r['psi']:.4f} | {r['status']} |\n" for r in rows]
    return "".join(out)
