from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from churn import build_pipeline, generate, TARGET


def test_pipeline_learns_signal():
    df = generate(2000)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=0)
    pipe = build_pipeline().fit(Xtr, ytr)
    auc = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
    assert auc > 0.75            # well above random


def test_handles_unseen_categories():
    df = generate(500)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    pipe = build_pipeline().fit(X, y)
    novel = X.iloc[[0]].copy()
    novel["payment_method"] = "crypto-wallet"     # unseen category
    # OneHotEncoder(handle_unknown="ignore") must not crash.
    assert pipe.predict_proba(novel).shape == (1, 2)
