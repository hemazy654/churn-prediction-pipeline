# Churn Prediction Pipeline

A **production-style scikit-learn pipeline** that predicts customer churn —
preprocessing, model, and evaluation wired together the way you'd actually ship
it, not a one-off notebook.

This is the "real-world" counterpart to the from-scratch ML repos: it shows
fluency with the standard tooling teams use day to day.

## What makes it production-shaped

- **One `Pipeline` object** holds imputation → scaling → one-hot encoding →
  gradient-boosted classifier, so there's **no train/serve skew**
- `ColumnTransformer` handles numeric and categorical columns correctly
- `OneHotEncoder(handle_unknown="ignore")` survives **unseen categories** at
  serve time (verified by a test)
- **5-fold cross-validated ROC-AUC**, not a single lucky split
- **Feature importances** surfaced as human-readable churn drivers
- The fitted pipeline **serialises to one `.joblib`** and reloads for scoring

## Run it

```bash
pip install -r requirements.txt

python train.py        # CV + holdout metrics, drivers, saves model.joblib
python predict.py      # score example customers with the saved model
pytest                 # AUC threshold + unseen-category safety
```

Example output:

```
5-fold CV ROC-AUC: 0.842 ± 0.011
holdout ROC-AUC: 0.849
churn rate: 38.4%

              precision    recall  f1-score   support
        stay       0.83      0.86      0.84       493
       churn       0.76      0.72      0.74       307

top churn drivers:
   0.231  num__tenure_months
   0.184  cat__contract_month-to-month
   0.122  num__monthly_charges
   ...
```

## Layout

```
churn/data.py       synthetic Telco-shaped data generator + column groups
churn/pipeline.py   build_pipeline(), feature names, importances
train.py            train, cross-validate, evaluate, persist
predict.py          load model + score new customers
tests/              learns real signal; tolerates unseen categories
```

## License

MIT
