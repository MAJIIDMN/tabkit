"""Model registry (versioned folders): each `tabkit train` saves a numbered version folder that `tabkit score` loads."""

from __future__ import annotations

import json
import platform
import re
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml

from tabkit.config import PipelineConfig
from tabkit.core.registry import FEATURES
from tabkit.core.schema import Features
from tabkit.core.stages import Calibrator, Model, ThresholdRule
from tabkit.data.validate import validate
from tabkit.pipeline import RunResult
from tabkit.report import write_run

TRACKED = ["tabkit", "scikit-learn", "pandas", "numpy"]
VERSION_DIR = re.compile(r"^v(\d+)$")


def _versions(folder: Path) -> list[int]:
    if not folder.is_dir():
        return []
    return sorted(int(m[1]) for p in folder.iterdir() if (m := VERSION_DIR.match(p.name)))


def save_version(result: RunResult, root: Path) -> Path:
    """Write the run to root/<name>/v<N>/ (N = last version + 1) with a manifest.json."""
    folder = Path(root) / result.config.name
    number = (_versions(folder) or [0])[-1] + 1
    target = write_run(result, folder / f"v{number}")
    manifest = {
        "name": result.config.name,
        "version": number,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_hash": result.metrics["data"]["hash"],
        "versions": {"python": platform.python_version(), **{p: version(p) for p in TRACKED}},
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return target


@dataclass
class Bundle:
    path: Path
    config: PipelineConfig
    model: Model
    calibrator: Calibrator
    rule: ThresholdRule
    manifest: dict[str, Any]

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score rows with the saved model, calibrator and threshold rule.

        Window features see only the rows passed in, so include each entity's recent history.
        """
        schema = self.config.data_schema
        feats = self.features(frame).frame
        prob = self.calibrator.transform(self.model.predict_proba(feats))
        out = pd.DataFrame({"score": prob, "flag": self.rule.decide(prob, feats)})
        if schema.id:
            out.insert(0, schema.id, feats[schema.id].to_numpy())
        return out

    def features(self, frame: pd.DataFrame) -> Features:
        """Validate unlabelled rows and compute the feature stage the model was trained with."""
        schema = self.config.data_schema
        clean = validate(frame, schema, labelled=False)
        return FEATURES.create(self.config.features).transform(clean, schema)


def load_bundle(path: str | Path) -> Bundle:
    """Load a version folder, or the newest version under a model-name folder."""
    path = Path(path)
    if not (path / "model.joblib").exists() and (numbers := _versions(path)):
        path = path / f"v{numbers[-1]}"
    if not (path / "model.joblib").exists():
        raise FileNotFoundError(f"no model.joblib in {path}; create one with `tabkit train`")
    manifest_file = path / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    for package, saved in manifest.get("versions", {}).items():
        if package in TRACKED and saved != version(package):
            warnings.warn(
                f"{path} was saved with {package} {saved}, this environment has "
                f"{version(package)}; scores may differ",
                stacklevel=2,
            )
    config = PipelineConfig.model_validate(yaml.safe_load((path / "config.yaml").read_text()))
    parts = joblib.load(path / "model.joblib")
    return Bundle(path, config, parts["model"], parts["calibrator"], parts["rule"], manifest)
