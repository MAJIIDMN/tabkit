"""Model adapters for optional libraries, each behind an extra of the same name.

Categories reach every library as ordinal codes, the same encoding the built-in hgb uses.
"""

from __future__ import annotations

import importlib
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from tabkit.core.registry import MODELS
from tabkit.models import SklearnModel, ordinal_preprocessor


class Library(NamedTuple):
    module: str
    estimator: str
    seed_key: str
    defaults: dict[str, Any]


LIBRARIES: dict[str, Library] = {
    "lightgbm": Library("lightgbm", "LGBMClassifier", "random_state", {"verbose": -1}),
    "xgboost": Library("xgboost", "XGBClassifier", "random_state", {"tree_method": "hist"}),
    "catboost": Library("catboost", "CatBoostClassifier", "random_seed", {"verbose": 0}),
    "tabpfn": Library("tabpfn", "TabPFNClassifier", "random_state", {}),
}


def _estimator(impl: str, seed: int, **params: Any) -> Any:
    lib = LIBRARIES[impl]
    try:
        cls = getattr(importlib.import_module(lib.module), lib.estimator)
    except ImportError as e:
        raise ImportError(f"model '{impl}' needs its library: uv sync --extra {impl}") from e
    return cls(**{lib.seed_key: seed, **lib.defaults, **params})


def _pipeline(estimator: Any, numeric: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline([("prep", ordinal_preprocessor(numeric, categorical)), ("model", estimator)])


class BoostParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_estimators: int = Field(300, ge=1)
    learning_rate: float = Field(0.05, gt=0)
    options: dict[str, Any] = Field(
        default_factory=dict, description="Passed as is to the library's classifier."
    )


def _boosting(impl: str):
    def factory(
        params: BoostParams, numeric: list[str], categorical: list[str], seed: int = 0
    ) -> SklearnModel:
        estimator = _estimator(
            impl,
            seed,
            n_estimators=params.n_estimators,
            learning_rate=params.learning_rate,
            **params.options,
        )
        return SklearnModel(_pipeline(estimator, numeric, categorical), [*categorical, *numeric])

    factory.__doc__ = f"{LIBRARIES[impl].estimator} on ordinal-coded categories (extra `{impl}`)."
    return factory


for _impl in ["lightgbm", "xgboost", "catboost"]:
    MODELS.register(_impl, BoostParams)(_boosting(_impl))


class UnweightedModel(SklearnModel):
    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> UnweightedModel:
        if sample_weight is not None:
            raise ValueError("tabpfn does not take sample weights; set imbalance: none")
        return super().fit(X, y)


class TabPFNParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    options: dict[str, Any] = Field(
        default_factory=dict, description="Passed as is to TabPFNClassifier, e.g. device."
    )


@MODELS.register("tabpfn", TabPFNParams)
def tabpfn(
    params: TabPFNParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> UnweightedModel:
    """TabPFN foundation model (extra `tabpfn`: torch, weights download, GPU advised)."""
    estimator = _estimator("tabpfn", seed, **params.options)
    return UnweightedModel(_pipeline(estimator, numeric, categorical), [*categorical, *numeric])
