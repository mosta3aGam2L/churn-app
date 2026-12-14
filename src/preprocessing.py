import pandas as pd

from src.config import (
    BINARY_COLUMNS,
    COUNTED_SERVICES,
    FEATURES,
    INTERNET_SERVICES,
    STREAMING_SERVICES,
)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df = df.fillna(
        {
            "Avg Monthly Long Distance Charges": 0,
            "Avg Monthly GB Download": 0,
            "Multiple Lines": "No Phone Service",
            "Internet Type": "No Internet Service",
            "Offer": "None",
        }
    )
    df[INTERNET_SERVICES] = df[INTERNET_SERVICES].fillna("No")

    for column in BINARY_COLUMNS:
        values = df[column].map({"Yes": 1, "No": 0})
        if values.isna().any():
            raise ValueError(f"Column '{column}' must contain only Yes or No")
        df[column] = values.astype(int)

    df["Total Services"] = df[COUNTED_SERVICES].sum(axis=1)
    df["Streaming Services"] = df[STREAMING_SERVICES].sum(axis=1)

    return df[FEATURES]
