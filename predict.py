"""Score new customers with a saved pipeline.

    python train.py                 # produces model.joblib
    python predict.py               # scores a few example customers
"""
import argparse

import joblib
import pandas as pd

EXAMPLES = pd.DataFrame([
    {"tenure_months": 2, "monthly_charges": 95.0, "contract": "month-to-month",
     "internet_service": "fiber", "payment_method": "electronic-check",
     "tech_support": "no", "senior_citizen": 1},
    {"tenure_months": 60, "monthly_charges": 65.0, "contract": "two-year",
     "internet_service": "dsl", "payment_method": "credit-card",
     "tech_support": "yes", "senior_citizen": 0},
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.joblib")
    args = ap.parse_args()

    pipe = joblib.load(args.model)
    proba = pipe.predict_proba(EXAMPLES)[:, 1]
    for i, p in enumerate(proba):
        risk = "HIGH" if p >= 0.5 else "low"
        print(f"customer {i + 1}: churn probability {p:.1%}  [{risk} risk]")


if __name__ == "__main__":
    main()
