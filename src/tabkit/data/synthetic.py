"""Seeded fraud-like transactions: imbalanced, time-stamped, with drift and overlapping classes.

The numbers it produces are a smoke test for the pipeline, not evidence about real fraud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = np.array(
    ["grocery", "fuel", "restaurant", "retail", "travel", "electronics", "digital"]
)
LEGIT_MIX = np.array([0.30, 0.15, 0.20, 0.18, 0.05, 0.05, 0.07])
FRAUD_MIX = np.array([0.05, 0.05, 0.05, 0.15, 0.15, 0.30, 0.25])
DAY = 86_400


def make_transactions(
    n_rows: int = 20_000,
    n_entities: int = 800,
    days: int = 180,
    fraud_rate: float = 0.015,
    start: str = "2024-01-01",
    seed: int = 0,
) -> pd.DataFrame:
    """Columns: transaction_id, timestamp, card_id, amount, merchant_category, channel, is_fraud.

    Fraud comes in short bursts on one card (velocity), with larger amounts, more night-time and
    online activity. The fraud signal weakens over the period, and some legitimate rows share each
    fraud trait, so no single column separates the classes.
    """
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be in (0, 0.5)")
    rng = np.random.default_rng(seed)
    horizon = days * DAY
    n_fraud = max(1, round(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    activity = rng.gamma(2.0, 1.0, n_entities)
    log_mu = rng.normal(3.3, 0.6, n_entities)
    online_share = rng.beta(2.0, 5.0, n_entities)
    favourite = rng.choice(len(CATEGORIES), n_entities, p=LEGIT_MIX)

    ent = rng.choice(n_entities, n_legit, p=activity / activity.sum())
    day = rng.integers(0, days, n_legit)
    hour = np.clip(rng.normal(14, 4, n_legit), 0, 23.99)
    secs = day * DAY + hour * 3600
    # Some legitimate rows follow another purchase on the same card within minutes
    # (split payments, top-ups), so a burst alone is not proof of fraud.
    follow = rng.random(n_legit) < 0.04
    leaders = rng.integers(0, n_legit, follow.sum())
    ent[follow] = ent[leaders]
    secs[follow] = secs[leaders] + rng.exponential(900, follow.sum())
    big = rng.random(n_legit) < 0.05
    amount = np.exp(log_mu[ent] + 0.5 * rng.normal(size=n_legit) + 1.3 * big + 0.1 * secs / horizon)
    cat = np.where(
        rng.random(n_legit) < 0.5,
        favourite[ent],
        rng.choice(len(CATEGORIES), n_legit, p=LEGIT_MIX),
    )
    online = rng.random(n_legit) < online_share[ent]
    legit = pd.DataFrame(
        {
            "secs": secs,
            "card_id": ent,
            "amount": amount,
            "cat": cat,
            "online": online,
            "is_fraud": 0,
        }
    )

    rows: list[pd.DataFrame] = []
    left = n_fraud
    while left > 0:
        k = min(left, 1 + rng.poisson(2.0))
        left -= k
        card = rng.integers(0, n_entities)
        t0 = rng.uniform(0, horizon - DAY)
        progress = t0 / horizon
        night = rng.random() < 0.6
        start_hour = rng.uniform(0, 5) if night else rng.uniform(8, 22)
        t = np.floor(t0 / DAY) * DAY + start_hour * 3600 + np.cumsum(rng.exponential(1200, k))
        lift = 1.4 - 0.8 * progress
        rows.append(
            pd.DataFrame(
                {
                    "secs": t,
                    "card_id": card,
                    "amount": np.exp(log_mu[card] + lift + 0.7 * rng.normal(size=k)),
                    "cat": rng.choice(len(CATEGORIES), k, p=FRAUD_MIX),
                    "online": rng.random(k) < 0.85 - 0.25 * progress,
                    "is_fraud": 1,
                }
            )
        )

    df = pd.concat([legit, *rows], ignore_index=True)
    df["secs"] = df["secs"].clip(0, horizon - 1)
    df = df.sort_values(["secs", "card_id"], kind="stable").reset_index(drop=True)
    return pd.DataFrame(
        {
            "transaction_id": [f"t{i:06d}" for i in range(len(df))],
            "timestamp": pd.Timestamp(start) + pd.to_timedelta(df["secs"].round(), unit="s"),
            "card_id": [f"c{c:04d}" for c in df["card_id"]],
            "amount": df["amount"].round(2),
            "merchant_category": CATEGORIES[df["cat"].to_numpy()],
            "channel": np.where(df["online"], "online", "pos"),
            "is_fraud": df["is_fraud"].astype(int),
        }
    )
