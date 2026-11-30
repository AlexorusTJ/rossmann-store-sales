"""Clean train.csv and test.csv at row level and save clean_train.csv and clean_test.csv.

No rows are dropped here: closed days are kept so that date-based features
(e.g. days since/until a closure) can be computed later. 

"StateHoliday" = 0 renamed in "none"

Usage:
    uv run python src/cleaning_train_test.py
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"

STATE_HOLIDAY_VALUES = {"none", "a", "b", "c"}


def clean_state_holiday(df: pd.DataFrame) -> pd.DataFrame:
    # In the raw data "no holiday" appears both as 0 (int) and "0" (str).
    # Renamed to "none" so the column is text-only and is never re-read as numeric.
    df["StateHoliday"] = df["StateHoliday"].astype(str).replace("0", "none")
    return df


def clean_train(train: pd.DataFrame) -> pd.DataFrame:
    return clean_state_holiday(train.copy())


def clean_test(test: pd.DataFrame) -> pd.DataFrame:
    df = clean_state_holiday(test.copy())
    # Unknown opening status -> assume open: predicting a closed store that was
    # open costs the maximum RMSPE error, while predicting an open store that was
    # closed costs nothing (zero-sales days are ignored by the metric).
    df["Open"] = df["Open"].fillna(1).astype(int)
    return df


def validate(df: pd.DataFrame, name: str, n_rows: int) -> None:
    if len(df) != n_rows:
        raise ValueError(f"{name}: expected {n_rows} rows, got {len(df)}")
    if df.isna().any().any():
        raise ValueError(f"{name}: NaN values left after cleaning")
    unexpected = set(df["StateHoliday"].unique()) - STATE_HOLIDAY_VALUES
    if unexpected:
        raise ValueError(f"{name}: unexpected StateHoliday values {unexpected}")


def main() -> None:
    # Read StateHoliday as str so that 0 and "0" are not split by type inference.
    train = pd.read_csv(DATA_DIR / "train.csv", dtype={"StateHoliday": str})
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"StateHoliday": str})

    clean_tr = clean_train(train)
    clean_te = clean_test(test)

    validate(clean_tr, "train", len(train))
    validate(clean_te, "test", len(test))

    clean_tr.to_csv(DATA_DIR / "clean_train.csv", index=False)
    clean_te.to_csv(DATA_DIR / "clean_test.csv", index=False)
    print(f"Saved clean_train.csv: {clean_tr.shape[0]} rows, {clean_tr.shape[1]} columns")
    print(f"Saved clean_test.csv: {clean_te.shape[0]} rows, {clean_te.shape[1]} columns")


if __name__ == "__main__":
    main()