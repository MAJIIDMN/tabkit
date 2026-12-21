"""A project-side model registered through `plugins:`; the README shows this file."""

from pydantic import BaseModel
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

from tabkit.core.registry import MODELS
from tabkit.models import SklearnModel, linear_preprocessor


class ExtraTreesParams(BaseModel):
    n_estimators: int = 200
    min_samples_leaf: int = 5


@MODELS.register("extra_trees", ExtraTreesParams)
def extra_trees(params: ExtraTreesParams, numeric, categorical, seed=0):
    """Extremely randomised trees on one-hot and scaled columns."""
    pipe = Pipeline(
        [
            ("prep", linear_preprocessor(numeric, categorical)),
            ("model", ExtraTreesClassifier(**params.model_dump(), random_state=seed, n_jobs=1)),
        ]
    )
    return SklearnModel(pipe, [*categorical, *numeric])
