"""Clean store.csv and save it as clean_store.csv, ready to be merged on `Store`.

Usage:
    uv run python src/cleaning_store.py
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"

# Promo2 fields are NaN only when Promo2 == 0, i.e. "not applicable".
NO_PROMO2 = "NoPromo2"  # not "None": read_csv would parse it back as NaN

# Stores with no CompetitionDistance also lack CompetitionOpenSince:
# treated as having no competitor nearby.
NO_COMPETITION_DISTANCE = 100_000  # metres, above the observed max (75,860)

# Competitor exists but opening date is unknown: assume it predates the data.
OLD_COMPETITION_YEAR = 1900
OLD_COMPETITION_MONTH = 1


def clean_store(store: pd.DataFrame) -> pd.DataFrame:
    df = store.copy()

    df["Promo2SinceWeek"] = df["Promo2SinceWeek"].fillna(0).astype(int)
    df["Promo2SinceYear"] = df["Promo2SinceYear"].fillna(0).astype(int)
    df["PromoInterval"] = (
        df["PromoInterval"].fillna(NO_PROMO2).str.replace("Sept", "Sep", regex=False)
    )

    if NO_COMPETITION_DISTANCE <= df["CompetitionDistance"].max():
        raise ValueError("NO_COMPETITION_DISTANCE must exceed the observed maximum")
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(NO_COMPETITION_DISTANCE)

    df["CompetitionOpenSinceYear"] = (
        df["CompetitionOpenSinceYear"].fillna(OLD_COMPETITION_YEAR).astype(int)
    )
    df["CompetitionOpenSinceMonth"] = (
        df["CompetitionOpenSinceMonth"].fillna(OLD_COMPETITION_MONTH).astype(int)
    )
    return df


def validate_store(df: pd.DataFrame) -> None:
    if not df["Store"].is_unique:
        raise ValueError("Store is not unique: merge would duplicate rows")
    if df.isna().any().any():
        raise ValueError("NaN values left after cleaning")


def main() -> None:
    clean = clean_store(pd.read_csv(DATA_DIR / "store.csv"))
    validate_store(clean)
    clean.to_csv(DATA_DIR / "clean_store.csv", index=False)
    print(f"Saved clean_store.csv: {clean.shape[0]} rows, {clean.shape[1]} columns")


if __name__ == "__main__":
    main()