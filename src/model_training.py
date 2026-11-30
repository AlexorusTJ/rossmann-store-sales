"""Train an XGBoost model on Rossmann sales on only Sales >0.

Usage:
    uv run python src/model_training.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
SUBMISSION_DIR = ROOT / "submissions"
MODEL_DIR = ROOT / "models"

# --- Load data ----------------------------------------------------------------
train = pd.read_csv(DATA_DIR / "train_features.csv", parse_dates=["Date"])
test = pd.read_csv(DATA_DIR / "test_features.csv", parse_dates=["Date"])

# Keep only rows the metric scores: days with zero sales are ignored by RMSPE.
train = train[train["Sales"] > 0].reset_index(drop=True)

# Not features: target, leakage (Customers), split/submission keys, and Open
# (always 1 after the filter above; used only to set closed test days to 0).
exclude = ["Sales", "Customers", "Date", "Open", "Id"]
features = [c for c in train.columns if c not in exclude]
print(f"Features ({len(features)}): {features}")

# --- Temporal split: last 48 days of train, same horizon as the test set --------
valid_start = pd.Timestamp("2015-06-14")
fit = train[train["Date"] < valid_start]
valid = train[train["Date"] >= valid_start]
print(f"Fit: {len(fit)} rows | Validation: {len(valid)} rows")

# Validation is also scored on test stores only (the 856 stores we must predict).
in_test = valid["Store"].isin(test["Store"]).to_numpy()


def rmspe(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))


# --- Baseline: median sales per store and day of week --------------------------
medians = fit.groupby(["Store", "DayOfWeek"])["Sales"].median().rename("Pred")
baseline_pred = valid[["Store", "DayOfWeek"]].join(medians, on=["Store", "DayOfWeek"])["Pred"]
baseline_pred = baseline_pred.fillna(valid["Store"].map(fit.groupby("Store")["Sales"].median()))
baseline_pred = baseline_pred.to_numpy()

print(f"Baseline RMSPE: {rmspe(valid['Sales'], baseline_pred):.4f} | "
      f"test stores only: {rmspe(valid['Sales'][in_test], baseline_pred[in_test]):.4f}")

# --- XGBoost on log1p(Sales): errors on the log scale are relative errors -------
params = dict(
    learning_rate=0.05,
    max_depth=10,
    subsample=0.9,
    colsample_bytree=0.7,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

model = XGBRegressor(n_estimators=5000, early_stopping_rounds=100, **params)
model.fit(
    fit[features], np.log1p(fit["Sales"]),
    eval_set=[(valid[features], np.log1p(valid["Sales"]))],
    verbose=500,
)

valid_pred = np.expm1(model.predict(valid[features]))
print(f"XGBoost RMSPE: {rmspe(valid['Sales'], valid_pred):.4f} | "
      f"test stores only: {rmspe(valid['Sales'][in_test], valid_pred[in_test]):.4f}")

# --- Correction factor: RMSPE penalises over-prediction more than under-prediction,
# so the optimal prediction is slightly below the expected value. Chosen on validation.
factors = np.arange(0.950, 1.021, 0.001)
scores = [rmspe(valid["Sales"], valid_pred * f) for f in factors]
best_factor = factors[int(np.argmin(scores))]

print(f"Best correction factor: {best_factor:.3f}")
print(f"XGBoost RMSPE corrected: {min(scores):.4f} | "
      f"test stores only: {rmspe(valid['Sales'][in_test], valid_pred[in_test] * best_factor):.4f}")

n_trees = model.best_iteration + 1
print(f"Best number of trees: {n_trees}")

# --- Final model: all training data (validation included), same number of trees --
final_model = XGBRegressor(n_estimators=n_trees, **params)
final_model.fit(train[features], np.log1p(train["Sales"]))

# --- Submission -------------------------------------------------------------------
test["Sales"] = np.expm1(final_model.predict(test[features])) * best_factor
test.loc[test["Open"] == 0, "Sales"] = 0  # closed days have zero sales

SUBMISSION_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
test[["Id", "Sales"]].sort_values("Id").to_csv(SUBMISSION_DIR / "submission.csv", index=False)
final_model.save_model(MODEL_DIR / "xgb_final.json")
print(f"Saved submission.csv ({len(test)} rows) and xgb_final.json")