"""Optional HTTP scoring service (`pip install tabkit[api]`): POST /score on a saved model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from tabkit.data.validate import SchemaError
from tabkit.registry import load_bundle


class ScoreRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(
        min_length=1, description="Raw rows with the schema's columns; include entity history."
    )


def create_app(model_dir: str | Path) -> FastAPI:
    bundle = load_bundle(model_dir)
    app = FastAPI(title="tabkit scoring", version=str(bundle.manifest.get("version", "")))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "model": bundle.config.name,
            "version": bundle.manifest.get("version"),
            "path": str(bundle.path),
        }

    @app.post("/score")
    def score(request: ScoreRequest) -> dict[str, Any]:
        try:
            scored = bundle.score(pd.DataFrame(request.rows))
        except SchemaError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        return {"rule": bundle.parts["rule"].describe(), "results": scored.to_dict("records")}

    return app
