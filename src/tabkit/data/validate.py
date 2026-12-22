"""Check a frame against its declared schema and coerce column types."""

from __future__ import annotations

import pandas as pd

from tabkit.core.schema import DataSchema


class SchemaError(ValueError):
    """The data does not match the declared schema. The message lists every problem found."""


def validate(frame: pd.DataFrame, schema: DataSchema, labelled: bool = True) -> pd.DataFrame:
    """`labelled=False` is for scoring: the target is then neither required nor checked."""
    problems: list[str] = []
    required = [c for c in schema.required if labelled or c != schema.target]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    # A unique row index lets later stages join computed columns back safely.
    out = frame.reset_index(drop=True)

    if labelled:
        target = out[schema.target]
        if target.isna().any():
            problems.append(f"target {schema.target!r} has {int(target.isna().sum())} null values")
        else:
            values = set(pd.unique(target).tolist())
            if not values <= {0, 1}:
                problems.append(
                    f"target {schema.target!r} must be binary 0/1, found {sorted(map(str, values))[:5]}"
                )
            elif len(values) < 2:
                problems.append(f"target {schema.target!r} has a single class")
            else:
                out[schema.target] = target.astype(int)

    if schema.time:
        parsed = out[schema.time]
        if not pd.api.types.is_datetime64_any_dtype(parsed):
            parsed = pd.to_datetime(parsed, errors="coerce", format="mixed")
        bad = int(parsed.isna().sum())
        if bad:
            problems.append(f"time column {schema.time!r} has {bad} unparseable or null values")
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_convert(None)
        out[schema.time] = parsed

    for col in schema.numeric:
        coerced = pd.to_numeric(out[col], errors="coerce")
        bad = int((coerced.isna() & out[col].notna()).sum())
        if bad:
            problems.append(f"numeric column {col!r} has {bad} non-numeric values")
        # float32 stays float32 so large frames keep half the memory; everything else is float64.
        out[col] = coerced if coerced.dtype == "float32" else coerced.astype(float)

    for col in [*schema.categorical, *([schema.entity] if schema.entity else [])]:
        out[col] = out[col].astype("string").fillna("__missing__").astype(object)

    if problems:
        raise SchemaError("; ".join(problems))
    return out
