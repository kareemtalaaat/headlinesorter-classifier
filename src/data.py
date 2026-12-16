"""Load the headline file, audit it, and make the three stratified splits.

Seed 42 everywhere, so every student of this project gets the same rows in the
same splits.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA, SEED, TEST_SIZE, VAL_SIZE

TEXT = "Headline"
LABEL = "Topic"


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA / "headlines.csv")
    print(f"shape {df.shape}")
    print(f"columns {df.columns.tolist()}")
    print(f"labels {sorted(df[LABEL].unique())}")
    print("headlines per label:")
    print(df[LABEL].value_counts().to_string())
    duplicates = int(df.duplicated(subset=[TEXT]).sum())
    print(f"exact duplicate headlines: {duplicates} (dropped before splitting)")
    df = df.drop_duplicates(subset=[TEXT]).reset_index(drop=True)
    print(f"rows after dropping duplicates: {len(df)}")
    return df


def split(df: pd.DataFrame):
    """Stratified 70/15/15 train/validation/test, seed 42."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[LABEL], random_state=SEED
    )
    val_share = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val[LABEL], random_state=SEED
    )
    for name, part in (("train", train), ("validation", val), ("test", test)):
        print(f"{name:10s} {len(part):5,} rows  {part[LABEL].value_counts().to_dict()}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    split(load())
