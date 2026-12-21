import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

from tabkit.core.registry import CALIBRATION


@pytest.fixture(scope="module")
def overconfident():
    # True probability q; the model reports q**0.3, i.e. far too high for rare positives.
    rng = np.random.default_rng(0)
    q = rng.beta(0.5, 20, 20_000)
    y = (rng.random(q.size) < q).astype(int)
    return q**0.3, y


@pytest.mark.parametrize("impl", ["sigmoid", "isotonic"])
def test_calibration_lowers_brier_on_held_out_rows(overconfident, impl):
    raw, y = overconfident
    half = len(y) // 2
    cal = CALIBRATION.create({"impl": impl}).fit(raw[:half], y[:half])
    fixed = cal.transform(raw[half:])
    assert brier_score_loss(y[half:], fixed) < 0.7 * brier_score_loss(y[half:], raw[half:])
    assert ((fixed >= 0) & (fixed <= 1)).all()
    assert roc_auc_score(y[half:], fixed) == pytest.approx(
        roc_auc_score(y[half:], raw[half:]), abs=0.01
    )


def test_identity_and_input_checks():
    scores = np.array([0.2, 0.7])
    assert (
        CALIBRATION.create({"impl": "none"}).fit(scores, None).transform(scores) == scores
    ).all()
    with pytest.raises(ValueError, match="non-empty"):
        CALIBRATION.create({"impl": "isotonic"}).fit(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="single class"):
        CALIBRATION.create({"impl": "sigmoid"}).fit(scores, np.array([0, 0]))
