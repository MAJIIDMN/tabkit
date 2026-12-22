"""Explain stage: which features the model leans on, measured on the test slice."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import average_precision_score

from tabkit.core.registry import EXPLAIN, NoParams
from tabkit.core.stages import Model


class NoExplainer:
    def explain(self, model: Model, frame: pd.DataFrame, y: np.ndarray, columns: list[str]) -> None:
        return None


@EXPLAIN.register("none")
def no_explainer(params: NoParams) -> NoExplainer:
    """Skip explanations."""
    return NoExplainer()


class PermutationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_repeats: int = Field(5, ge=1, le=50)
    max_rows: int = Field(5000, ge=100, description="Rows sampled from the test slice.")
    seed: int = 0


class Permutation:
    def __init__(self, params: PermutationParams):
        self.p = params

    def explain(
        self, model: Model, frame: pd.DataFrame, y: np.ndarray, columns: list[str]
    ) -> dict[str, Any]:
        rng = np.random.default_rng(self.p.seed)
        y = np.asarray(y)
        if len(frame) > self.p.max_rows:
            pick = rng.choice(len(frame), self.p.max_rows, replace=False)
            frame, y = frame.iloc[pick], y[pick]
        base = average_precision_score(y, model.predict_proba(frame))
        rows = []
        for col in columns:
            drops = []
            for _ in range(self.p.n_repeats):
                shuffled = frame.copy()
                shuffled[col] = rng.permutation(shuffled[col].to_numpy())
                drops.append(base - average_precision_score(y, model.predict_proba(shuffled)))
            rows.append(
                {"feature": col, "mean": float(np.mean(drops)), "std": float(np.std(drops))}
            )
        rows.sort(key=lambda r: r["mean"], reverse=True)
        return {
            "method": f"drop in PR-AUC when a column is shuffled ({self.p.n_repeats} repeats, "
            f"{len(frame)} test rows, raw scores)",
            "importance": rows,
        }


@EXPLAIN.register("permutation", PermutationParams)
def permutation(params: PermutationParams) -> Permutation:
    """Permutation importance: drop in test PR-AUC when one column is shuffled; any model."""
    return Permutation(params)


class LinearParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_rows: int = Field(5, ge=0, description="Highest-scored test rows to break down.")
    top_features: int = Field(3, ge=1, description="Contributions listed per row.")


class Linear:
    def __init__(self, params: LinearParams):
        self.p = params

    def contributions(self, model: Model, frame: pd.DataFrame) -> pd.DataFrame:
        """Log-odds contribution of each input column per row, relative to an all-zero encoded row.

        For the logreg pipeline (scaled numerics, one-hot categories) the row sum plus the
        intercept equals the model's log-odds.
        """
        pipeline = getattr(model, "pipeline", None)
        steps = getattr(pipeline, "named_steps", {})
        if not hasattr(steps.get("model"), "coef_") or "prep" not in steps:
            raise ValueError(
                "the linear explainer needs the logreg model (a fitted linear pipeline)"
            )
        prep, coef = steps["prep"], steps["model"].coef_[0]
        encoded = prep.transform(frame[model.columns])
        encoded = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)
        per_encoded = encoded * coef
        out = pd.DataFrame(0.0, index=frame.index, columns=model.columns)
        for j, name in enumerate(prep.get_feature_names_out()):
            out[_source_column(name, model.columns)] += per_encoded[:, j]
        return out

    def explain(
        self, model: Model, frame: pd.DataFrame, y: np.ndarray, columns: list[str]
    ) -> dict[str, Any]:
        contrib = self.contributions(model, frame)
        mean_abs = contrib.abs().mean().sort_values(ascending=False)
        scores = model.predict_proba(frame)
        rows = []
        for i in np.argsort(-scores, kind="stable")[: self.p.top_rows]:
            top = contrib.iloc[i].reindex(contrib.iloc[i].abs().sort_values(ascending=False).index)
            rows.append(
                {
                    "row": int(frame.index[i]),
                    "score": float(scores[i]),
                    "top": [
                        {"feature": f, "contribution": float(v)}
                        for f, v in top.head(self.p.top_features).items()
                    ],
                }
            )
        return {
            "method": "mean absolute log-odds contribution on the test slice (linear model)",
            "importance": [
                {"feature": f, "mean": float(v), "std": None} for f, v in mean_abs.items()
            ],
            "rows": rows,
        }


def _source_column(encoded_name: str, columns: list[str]) -> str:
    """Map 'cat__shade_red' or 'num__missingindicator_amount' back to the input column."""
    name = encoded_name.split("__", 1)[-1].removeprefix("missingindicator_")
    matches = [c for c in columns if name == c or name.startswith(f"{c}_")]
    return max(matches, key=len)


@EXPLAIN.register("linear", LinearParams)
def linear(params: LinearParams) -> Linear:
    """Per-row log-odds contributions of each column for the logreg model."""
    return Linear(params)
