"""Merge cleaned data with store info and build model-ready features.

Train and test are combined before building features, so that date-based
features (e.g. days until the next closure) are continuous across the
train/test boundary and computed identically for both sets.

Usage:
    uv run python src/feature_engineering.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"

SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
ASSORTMENT_ORDER = {"a": 0, "b": 1, "c": 2}  # basic < extra < extended
# Fixed English abbreviations, matching PromoInterval (independent of system locale).
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Distances to closures are capped: beyond this, a closure is too far to matter,
# and the cap also replaces "no closure observed" at the edges of the data.
CLOSURE_CAP_DAYS = 60


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "clean_train.csv", parse_dates=["Date"])
    test = pd.read_csv(DATA_DIR / "clean_test.csv", parse_dates=["Date"])
    store = pd.read_csv(DATA_DIR / "clean_store.csv")
    return train, test, store


def combine(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [train.assign(Set="train"), test.assign(Set="test")],
        ignore_index=True,
    )


def merge_store(df: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    merged = df.merge(store, on="Store", how="left", validate="many_to_one")
    if len(merged) != len(df):
        raise ValueError("Merge changed the number of rows")
    if merged["StoreType"].isna().any():
        raise ValueError("Some stores are missing from clean_store.csv")
    return merged


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    # Days left until the end of the month (payday effects at month start/end).
    df["DaysToMonthEnd"] = df["Date"].dt.days_in_month - df["Day"]
    seasons = pd.get_dummies(df["Month"].map(SEASONS), prefix="Season", dtype=int)
    return pd.concat([df, seasons], axis=1)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    # Holiday type is dropped: Easter (b) and Christmas (c) never occur in the test period.
    df["IsStateHoliday"] = (df["StateHoliday"] != "none").astype(int)
    # StoreType has no natural order -> one-hot; Assortment does -> ordinal.
    store_types = pd.get_dummies(df["StoreType"], prefix="StoreType", dtype=int)
    df["Assortment"] = df["Assortment"].map(ASSORTMENT_ORDER)
    df["CompetitionDistance"] = np.log1p(df["CompetitionDistance"])
    return pd.concat([df, store_types], axis=1).drop(columns=["StateHoliday", "StoreType"])


def add_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    # store.csv gives a single opening date per store: turn it into the state on each day.
    df["CompetitionMonths"] = (
        (df["Year"] - df["CompetitionOpenSinceYear"]) * 12
        + (df["Month"] - df["CompetitionOpenSinceMonth"])
    )
    df["CompetitionOpen"] = (df["CompetitionMonths"] >= 0).astype(int)
    return df.drop(columns=["CompetitionOpenSinceYear", "CompetitionOpenSinceMonth"])


def add_promo2_features(df: pd.DataFrame) -> pd.DataFrame:
    # Start date of Promo2 per store (ISO year + week), computed once per store.
    stores = df.drop_duplicates("Store").set_index("Store")
    stores = stores[stores["Promo2"] == 1]
    start = pd.to_datetime(
        stores["Promo2SinceYear"].astype(str) + "-W"
        + stores["Promo2SinceWeek"].astype(str).str.zfill(2) + "-1",
        format="%G-W%V-%u",
    )
    promo2_start = df["Store"].map(start)

    df["Promo2Active"] = (promo2_start.notna() & (df["Date"] >= promo2_start)).astype(int)
    df["Promo2Weeks"] = ((df["Date"] - promo2_start).dt.days // 7).where(
        df["Promo2Active"] == 1, 0
    ).astype(int)

    month_abbr = df["Month"].map(lambda m: MONTH_ABBR[m - 1])
    in_interval = [m in s.split(",") for m, s in zip(month_abbr, df["PromoInterval"])]
    df["IsPromo2Month"] = (df["Promo2Active"] == 1) & pd.Series(in_interval, index=df.index)
    df["IsPromo2Month"] = df["IsPromo2Month"].astype(int)

    return df.drop(columns=["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"])


def add_closure_features(df: pd.DataFrame) -> pd.DataFrame:
    # Requires df sorted by Store, Date. A "closure" is a day with Open == 0 or a
    # missing date range (e.g. the 180 stores absent from July to December 2014).
    by_store = df.groupby("Store")["Date"]
    one_day = pd.Timedelta(days=1)

    prev_date, next_date = by_store.shift(1), by_store.shift(-1)
    closed = df["Date"].where(df["Open"] == 0)
    gap_before = (df["Date"] - one_day).where(df["Date"] - prev_date > one_day)
    gap_after = (df["Date"] + one_day).where(next_date - df["Date"] > one_day)

    last_closure = pd.concat([closed, gap_before], axis=1).max(axis=1)
    next_closure = pd.concat([closed, gap_after], axis=1).min(axis=1)
    last_closure = last_closure.groupby(df["Store"]).ffill()
    next_closure = next_closure.groupby(df["Store"]).bfill()

    df["DaysSinceClosure"] = (
        (df["Date"] - last_closure).dt.days.fillna(CLOSURE_CAP_DAYS)
        .clip(upper=CLOSURE_CAP_DAYS).astype(int)
    )
    df["DaysUntilClosure"] = (
        (next_closure - df["Date"]).dt.days.fillna(CLOSURE_CAP_DAYS)
        .clip(upper=CLOSURE_CAP_DAYS).astype(int)
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    df = add_date_features(df)
    df = encode_categoricals(df)
    df = add_competition_features(df)
    df = add_promo2_features(df)
    df = add_closure_features(df)
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["Set"] == "train"].drop(columns=["Set", "Id"])
    test = df[df["Set"] == "test"].drop(columns=["Set", "Sales", "Customers"])
    test = test.astype({"Id": int}).sort_values("Id")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def validate(df: pd.DataFrame, name: str) -> None:
    if df.isna().any().any():
        raise ValueError(f"{name}: NaN values in features")
    non_numeric = df.drop(columns="Date").select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"{name}: non-numeric columns {non_numeric}")


def main() -> None:
    train, test, store = load_data()

    df = combine(train, test)
    df = merge_store(df, store)
    df = add_features(df)
    train_fe, test_fe = split(df)

    if len(train_fe) != len(train) or len(test_fe) != len(test):
        raise ValueError("Row counts changed during feature engineering")
    validate(train_fe, "train")
    validate(test_fe, "test")

    train_fe.to_csv(DATA_DIR / "train_features.csv", index=False)
    test_fe.to_csv(DATA_DIR / "test_features.csv", index=False)
    print(f"Saved train_features.csv: {train_fe.shape[0]} rows, {train_fe.shape[1]} columns")
    print(f"Saved test_features.csv: {test_fe.shape[0]} rows, {test_fe.shape[1]} columns")


if __name__ == "__main__":
    main()