"""A production-style scikit-learn pipeline for churn prediction.

Everything — imputation, scaling, one-hot encoding, and the gradient-boosted
classifier — lives inside a single ``Pipeline`` object. That means there is no
train/serve skew: the exact transforms fitted on training data are reapplied at
predict time, and the whole thing serialises to one file.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC


def build_pipeline(random_state=42) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", pre),
        ("model", GradientBoostingClassifier(random_state=random_state)),
    ])


def feature_names(pipeline: Pipeline):
    """Recover human-readable feature names after the ColumnTransformer."""
    return pipeline.named_steps["preprocess"].get_feature_names_out()


def top_importances(pipeline: Pipeline, k=8):
    names = feature_names(pipeline)
    importances = pipeline.named_steps["model"].feature_importances_
    order = importances.argsort()[::-1][:k]
    return [(names[i], float(importances[i])) for i in order]
