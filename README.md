# Rossmann Store Sales — Forecasting

> 🚧 **Work in progress**

## Problem

Forecasting daily sales for 1,115 Rossmann drugstores across Germany, based on the [Kaggle Rossmann Store Sales competition](https://www.kaggle.com/c/rossmann-store-sales). Sales are influenced by promotions, competition, school and state holidays, seasonality and locality.

## Evaluation metric

Submissions are evaluated with the **Root Mean Square Percentage Error (RMSPE)**:

$$
\text{RMSPE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\frac{y_i - \hat{y}_i}{y_i}\right)^2}
$$

where $y_i$ is the actual sales of a store on a given day and $\hat{y}_i$ the prediction. Days with zero sales are ignored in scoring.

## How to run

```bash
uv sync
kaggle competitions download -c rossmann-store-sales -p datasets

uv run python src/cleaning_store.py         # -> clean_store.csv
uv run python src/cleaning_train_test.py    # -> clean_train.csv, clean_test.csv
uv run python src/feature_engineering.py # -> train_features.csv, test_features.csv
uv run python src/model_training.py      # -> submissions/submission.csv
```

## Results

**What was done**

1. **Exploratory analysis** of the three files, which surfaced several data issues: mixed types in `StateHoliday`, 180 stores missing for six months in 2014, 54 open days with zero sales, missing values in `store.csv` and in the test `Open` column.
2. **Cleaning** of `store.csv` at store level and of train/test at row level, without dropping any row.
3. **Feature engineering** on train and test combined: merge with store data, calendar features, categorical encoding, and features that turn static store information (competitor opening, Promo2 start) into the state on each day, plus distances to store closures.
4. **Training**: XGBoost on `log1p(Sales)`, validated on the last 48 days of the training data, then retrained on all data and scaled by an RMSPE correction factor.

**Scores** (Kaggle scores are late submissions)

| Model | Validation RMSPE | Kaggle public | Kaggle private |
|---|---|---|---|
| Baseline: median sales per store and day of week | 0.2360 | – | – |
| XGBoost | 0.1187 | 0.12387 | 0.14068 |
| XGBoost + correction factor (0.989) | **0.1181** | **0.12271** | **0.13749** |

## Reasons

**Data cleaning**
- `StateHoliday`: "no holiday" appeared both as `0` and `"0"`; unified and renamed `"none"` so the column is text-only and is never re-read as numeric.
- `Open` NaN in test (11 days, store 622) set to 1: predicting a closed store that was open costs the maximum error, predicting an open store that was closed costs nothing.
- Promo2 NaN in `store.csv` filled as "not participating": they occur only and always when `Promo2 = 0`, so they mean "not applicable", not missing.
- `PromoInterval`: `Sept` renamed `Sep`, so all months match the same 3-letter abbreviations.
- `CompetitionDistance` NaN (stores 291, 622, 879) set to 100,000 m: these stores have no competition data at all, so they are treated as having no competitor nearby.
- `CompetitionOpenSince` NaN set to January 1900: the competitor exists but its opening date is unknown, so it is assumed to predate the data; imputing a median date would invent an opening event.
- No rows dropped during cleaning: closed days are needed to compute closure-related features.

**Training data**
- Only rows with `Sales > 0` used for training: closed days always have zero sales and zero-sales days are ignored by the metric.
- 54 open days with zero sales excluded by the same rule: they would teach the model that an open store can sell nothing.
- `Customers` not used as a feature: it is not available in the test set (target leakage).
- `Id` kept only to build the submission.
- The 259 stores not present in the test set kept in training: they add examples of shared patterns (promotions, holidays, seasonality).

**Features**
- Train and test combined before building features, so date-based features are continuous across the boundary and computed identically.
- Year, month, day, days to month end and season extracted from the date.
- `StateHoliday` reduced to holiday yes/no: Easter and Christmas never occur in the test period.
- `StoreType` one-hot encoded (no natural order); `Assortment` ordinal (basic < extra < extended).
- `CompetitionDistance` log-transformed to compress very large distances.
- `CompetitionOpen` and `CompetitionMonths`: whether and for how long the competitor was open on each day, instead of a fixed store attribute.
- `Promo2Active`, `IsPromo2Month`, `Promo2Weeks`: whether Promo2 had started on each day, whether the month is a restart month, and for how long the store has participated.
- `DaysSinceClosure` / `DaysUntilClosure` (capped at 60): sales change around closures; the 180 stores missing from July to December 2014 are treated as closed in that period.
- `Store` used as an integer feature: tree models can learn each store's sales level.

**Model**
- Target `log1p(Sales)`: errors on the log scale are relative errors, consistent with RMSPE.
- Temporal validation on the last 48 days: same horizon as the test set; a random split would let the model see the future.
- Baseline median per store and day of week: a reference to check that the model adds real value.
- XGBoost with early stopping, then retrained on all data with the same number of trees: the most recent weeks are the most informative for the test period.
- Predictions multiplied by 0.989 (chosen on validation): RMSPE penalises over-prediction more than under-prediction, so the optimal prediction is slightly below the expected value.
- Closed test days set to 0.


## Author

**Alessio Trotta** — [GitHub](https://github.com/AlexorusTJ)
