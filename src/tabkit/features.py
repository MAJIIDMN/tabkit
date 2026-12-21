"""Feature stage: point-in-time window features per entity.

Every window is left-closed on time, so a row sees only rows of the same entity with a strictly
earlier timestamp: never itself, never a row at the same instant, never the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from tabkit.core.registry import FEATURES, NoParams
from tabkit.core.schema import DataSchema, Features


class NoFeatures:
    def transform(self, frame: pd.DataFrame, schema: DataSchema) -> Features:
        return Features(frame, list(schema.numeric), list(schema.categorical))


@FEATURES.register("none")
def no_features(params: NoParams) -> NoFeatures:
    """Use the schema's columns as they are."""
    return NoFeatures()


class WindowParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field(description="Numeric column to aggregate, e.g. amount.")
    windows: list[str] = Field(
        default_factory=lambda: ["1h", "24h", "7D"], description="pandas offsets."
    )
    history: str = Field("3650D", description="Look-back for the entity's past mean and count.")
    calendar: bool = Field(True, description="Add hour of day and day of week.")


class WindowFeatures:
    def __init__(self, params: WindowParams):
        self.p = params

    def transform(self, frame: pd.DataFrame, schema: DataSchema) -> Features:
        if not (schema.time and schema.entity):
            raise ValueError("window features need schema.time and schema.entity")
        value, time, entity = self.p.value, schema.time, schema.entity
        if value not in frame.columns:
            raise ValueError(f"window value column {value!r} is not in the data")

        ordered = frame[[entity, time, value]].sort_values([entity, time], kind="stable")
        groups = ordered.groupby(entity, sort=False)
        feats = pd.DataFrame(index=ordered.index)
        for w in self.p.windows:
            rolled = groups.rolling(w, on=time, closed="left")[value]
            feats[f"{value}_count_{w}"] = rolled.count().fillna(0).to_numpy()
            feats[f"{value}_sum_{w}"] = rolled.sum().fillna(0).to_numpy()

        past = groups.rolling(self.p.history, on=time, closed="left")
        feats["past_count"] = past[value].count().fillna(0).to_numpy()
        past_mean = past[value].mean().to_numpy()
        feats[f"{value}_past_mean"] = past_mean
        feats[f"{value}_vs_past_mean"] = ordered[value].to_numpy() / np.where(
            past_mean > 0, past_mean, np.nan
        )
        epoch_secs = (ordered[time] - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
        secs = ordered[[entity, time]].assign(_s=epoch_secs)
        last = (
            secs.groupby(entity, sort=False)
            .rolling(self.p.history, on=time, closed="left")["_s"]
            .max()
            .to_numpy()
        )
        feats["secs_since_last"] = secs["_s"].to_numpy() - last

        out = frame.join(feats)
        if self.p.calendar:
            out["hour"] = out[time].dt.hour + out[time].dt.minute / 60
            out["day_of_week"] = out[time].dt.day_of_week
        added = [c for c in out.columns if c not in frame.columns]
        return Features(out, [*schema.numeric, *added], list(schema.categorical))


@FEATURES.register("window", WindowParams)
def window_features(params: WindowParams) -> WindowFeatures:
    """Per-entity counts, sums, past mean, ratio to past mean and time since last, from past rows only."""
    return WindowFeatures(params)
