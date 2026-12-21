import pytest

from tabkit.core.schema import DataSchema
from tabkit.data.synthetic import make_transactions
from tabkit.data.validate import validate

SCHEMA = DataSchema(
    target="is_fraud",
    time="timestamp",
    entity="card_id",
    id="transaction_id",
    numeric=["amount"],
    categorical=["merchant_category", "channel"],
)


@pytest.fixture(scope="session")
def schema() -> DataSchema:
    return SCHEMA


@pytest.fixture(scope="session")
def toy():
    return validate(make_transactions(n_rows=4000, n_entities=200, seed=0), SCHEMA)
