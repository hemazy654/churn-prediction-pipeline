"""Generate a realistic synthetic telco customer base for churn modelling.

Mirrors the shape of the well-known Telco Churn dataset (tenure, contract,
charges, services) so the pipeline code is identical to what you'd run on real
data — but it ships with the repo and needs no download.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate(n=4000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 72, n)
    monthly = rng.uniform(20, 120, n).round(2)
    contract = rng.choice(["month-to-month", "one-year", "two-year"],
                          n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["dsl", "fiber", "none"], n, p=[0.35, 0.45, 0.20])
    payment = rng.choice(["electronic-check", "mailed-check", "bank-transfer", "credit-card"],
                        n, p=[0.35, 0.20, 0.22, 0.23])
    support = rng.choice(["yes", "no"], n, p=[0.4, 0.6])
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])

    # Latent churn risk: short tenure, month-to-month, fiber, e-check, no support raise it.
    logit = (
        1.4
        - 0.045 * tenure
        + 0.9 * (contract == "month-to-month")
        - 0.8 * (contract == "two-year")
        + 0.6 * (internet == "fiber")
        + 0.7 * (payment == "electronic-check")
        - 0.5 * (support == "yes")
        + 0.4 * senior
        + 0.012 * (monthly - 70)
        + rng.normal(0, 0.5, n)
    )
    churn = (1 / (1 + np.exp(-logit)) > rng.uniform(0, 1, n)).astype(int)

    return pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "contract": contract,
        "internet_service": internet,
        "payment_method": payment,
        "tech_support": support,
        "senior_citizen": senior,
        "churn": churn,
    })


NUMERIC = ["tenure_months", "monthly_charges", "senior_citizen"]
CATEGORICAL = ["contract", "internet_service", "payment_method", "tech_support"]
TARGET = "churn"
