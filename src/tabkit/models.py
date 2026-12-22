"""Model and imbalance stages.

Each model is a scikit-learn pipeline whose preprocessing is fit on the training slice only.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from tabkit.core.registry import IMBALANCE, MODELS, NoParams


class SklearnModel:
    """Wraps an sklearn pipeline: column order is fixed at fit time, scores are P(y=1)."""

    def __init__(self, pipeline: Pipeline, columns: list[str]):
        self.pipeline = pipeline
        self.columns = columns

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> SklearnModel:
        kwargs = {} if sample_weight is None else {"model__sample_weight": sample_weight}
        self.pipeline.fit(X[self.columns], y, **kwargs)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X[self.columns])[:, 1]


def linear_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """One-hot categories; median-impute (with missing flags) and scale numerics."""
    numeric_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", numeric_steps, numeric),
        ]
    )


def l2_strength(C: float) -> dict[str, float]:
    # scikit-learn 1.10 renamed C to alpha = 1 / C; older releases only know C.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return {"alpha": 1.0 / C}
    return {"C": C}


def ordinal_preprocessor(
    numeric: list[str], categorical: list[str], max_categories: int | None = None
) -> ColumnTransformer:
    """Categories as ordinal codes (unseen and missing -> NaN), numerics passed through."""
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
        max_categories=max_categories,
    )
    return ColumnTransformer([("cat", encoder, categorical), ("num", "passthrough", numeric)])


class LogregParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    C: float = Field(1.0, gt=0, description="Inverse L2 strength.")
    max_iter: int = Field(2000, ge=10)


@MODELS.register("logreg", LogregParams)
def logreg(
    params: LogregParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> SklearnModel:
    """L2 logistic regression with one-hot categories, median imputation and scaling."""
    pipe = Pipeline(
        [
            ("prep", linear_preprocessor(numeric, categorical)),
            (
                "model",
                LogisticRegression(
                    **l2_strength(params.C), max_iter=params.max_iter, random_state=seed
                ),
            ),
        ]
    )
    return SklearnModel(pipe, [*categorical, *numeric])


class HgbParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_iter: int = Field(200, ge=1)
    learning_rate: float = Field(0.1, gt=0)
    max_leaf_nodes: int = Field(31, ge=2)
    min_samples_leaf: int = Field(20, ge=1)
    l2_regularization: float = Field(0.0, ge=0)


@MODELS.register("hgb", HgbParams)
def hgb(
    params: HgbParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> SklearnModel:
    """scikit-learn HistGradientBoosting with native categories and missing values."""
    # HistGradientBoosting accepts at most 255 bins per categorical feature.
    prep = ordinal_preprocessor(numeric, categorical, max_categories=250)
    mask = [True] * len(categorical) + [False] * len(numeric)
    model = HistGradientBoostingClassifier(
        **params.model_dump(),
        categorical_features=mask if categorical else None,
        early_stopping=False,
        random_state=seed,
    )
    return SklearnModel(Pipeline([("prep", prep), ("model", model)]), [*categorical, *numeric])


class AnomalyModel(SklearnModel):
    """Unsupervised: fit ignores labels and weights; the score is the isolation anomaly score."""

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> AnomalyModel:
        self.pipeline.fit(X[self.columns])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # score_samples is the negated anomaly score of the original paper, which lies in (0, 1].
        return -self.pipeline.score_samples(X[self.columns])


class IsolationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_estimators: int = Field(200, ge=10)
    max_samples: int | float | str = Field("auto", description="Rows drawn per tree.")


@MODELS.register("isolation_forest", IsolationParams)
def isolation_forest(
    params: IsolationParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> AnomalyModel:
    """IsolationForest anomaly score, trained without labels; pair it with calibration."""
    prep = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical,
            ),
            ("num", SimpleImputer(strategy="median"), numeric),
        ]
    )
    model = IsolationForest(**params.model_dump(), random_state=seed)
    return AnomalyModel(Pipeline([("prep", prep), ("model", model)]), [*categorical, *numeric])


@MODELS.register("dummy")
def dummy(
    params: NoParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> SklearnModel:
    """Predicts the training prevalence for every row; the no-skill floor."""
    pipe = Pipeline([("model", DummyClassifier(strategy="prior"))])
    return SklearnModel(pipe, [*categorical, *numeric])


class NoWeights:
    def weights(self, y: np.ndarray) -> None:
        return None


@IMBALANCE.register("none")
def no_imbalance(params: NoParams) -> NoWeights:
    """Fit on the data as it is."""
    return NoWeights()


class ClassWeightParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    positive_weight: float | None = Field(
        None, gt=0, description="Weight of a positive row; default balances the two classes."
    )


class ClassWeights:
    def __init__(self, params: ClassWeightParams):
        self.positive_weight = params.positive_weight

    def weights(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y)
        if self.positive_weight is not None:
            return np.where(y == 1, self.positive_weight, 1.0)
        n, n_pos = len(y), int(y.sum())
        if n_pos in (0, n):
            raise ValueError("class weights need both classes in the training slice")
        return np.where(y == 1, n / (2 * n_pos), n / (2 * (n - n_pos)))


@IMBALANCE.register("class_weight", ClassWeightParams)
def class_weight(params: ClassWeightParams) -> ClassWeights:
    """Per-row weights so each class carries equal total weight (or a fixed positive weight)."""
    return ClassWeights(params)


class UndersampleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ratio: float = Field(10.0, gt=0, description="Negatives kept per positive.")
    seed: int = 0


class Undersample:
    def __init__(self, params: UndersampleParams):
        self.params = params

    def weights(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y)
        if not (y == 1).any():
            raise ValueError("undersampling found no positives in the training slice")
        negatives = np.flatnonzero(y == 0)
        keep = min(len(negatives), round(self.params.ratio * int((y == 1).sum())))
        chosen = np.random.default_rng(self.params.seed).choice(negatives, keep, replace=False)
        w = (y == 1).astype(float)
        w[chosen] = 1.0
        return w


@IMBALANCE.register("undersample", UndersampleParams)
def undersample(params: UndersampleParams) -> Undersample:
    """Keep every positive and a seeded random `ratio` negatives per positive (training slice only)."""
    return Undersample(params)
