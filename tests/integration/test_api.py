import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tabkit.api import create_app  # noqa: E402
from tabkit.config import load_config  # noqa: E402
from tabkit.data.synthetic import make_transactions  # noqa: E402
from tabkit.pipeline import run  # noqa: E402
from tabkit.registry import save_version  # noqa: E402

SMALL = {
    "dataset": {"impl": "synthetic", "n_rows": 3000, "n_entities": 150, "seed": 0},
    "model": {"max_iter": 40},
    "explain": {"impl": "none"},
    "evaluation": {"bootstrap": 0},
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    save_version(run(load_config("configs/toy.yaml", SMALL)), root)
    return TestClient(create_app(root / "toy-hgb"))


def test_health_names_the_model(client):
    body = client.get("/health").json()
    assert body["model"] == "toy-hgb" and body["version"] == 1


def test_score_returns_one_result_per_row(client):
    rows = json.loads(
        make_transactions(n_rows=50, seed=4)
        .drop(columns="is_fraud")
        .to_json(orient="records", date_format="iso")
    )
    response = client.post("/score", json={"rows": rows})
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["results"]) == 50
    first = body["results"][0]
    assert set(first) == {"transaction_id", "score", "flag"}
    assert 0 <= first["score"] <= 1
    assert "threshold" in body["rule"]


def test_rows_that_break_the_schema_get_422(client):
    response = client.post("/score", json={"rows": [{"amount": 3.0}]})
    assert response.status_code == 422
    assert "missing columns" in response.json()["detail"]
