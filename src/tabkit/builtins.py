"""Imports every built-in implementation module so each registers itself."""

from tabkit import (  # noqa: F401
    calibration,
    explain,
    external_models,
    features,
    metrics,
    models,
    split,
    threshold,
)
from tabkit.data import loaders  # noqa: F401
