"""Shared data loading and train/test split."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "blocks.csv"
PARAMS = ROOT / "models" / "params.json"
REPORT = ROOT / "report"
TEST_DAYS = 7
POOL_SHARE_WINDOW = 2016  # trailing blocks used to estimate pool shares


def load_blocks():
    df = pd.read_csv(DATA)
    df = df.drop_duplicates(subset="height").sort_values("height").reset_index(drop=True)
    return df


def split(df):
    """Temporal split: test = the most recent TEST_DAYS of blocks."""
    cutoff = df["timestamp"].max() - TEST_DAYS * 86400
    return df[df["timestamp"] < cutoff], df[df["timestamp"] >= cutoff], cutoff
