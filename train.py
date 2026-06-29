"""Train, evaluate, and persist the churn-prediction pipeline.

    python train.py                 # train, print metrics, save model.joblib
    python train.py --out churn.joblib
"""
import argparse

import joblib
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from churn import build_pipeline, generate, top_importances, TARGET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--samples", type=int, default=4000)
    args = ap.parse_args()

    df = generate(args.samples)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

    pipe = build_pipeline()

    cv = cross_val_score(pipe, Xtr, ytr, cv=5, scoring="roc_auc")
    print(f"5-fold CV ROC-AUC: {cv.mean():.3f} ± {cv.std():.3f}")

    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print(f"\nholdout ROC-AUC: {roc_auc_score(yte, proba):.3f}")
    print(f"churn rate: {y.mean():.1%}\n")
    print(classification_report(yte, pred, target_names=["stay", "churn"]))

    print("top churn drivers:")
    for name, imp in top_importances(pipe):
        print(f"  {imp:6.3f}  {name}")

    joblib.dump(pipe, args.out)
    print(f"\nsaved fitted pipeline → {args.out}")


if __name__ == "__main__":
    main()
