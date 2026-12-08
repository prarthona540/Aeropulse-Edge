"""Preprocessing pipeline for raw multi-channel sensor dataset."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Sequence

import pandas as pd

SENSOR_COLS: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6")
LABEL_COL: str = "label"
SESSION_COL: str = "session_id"
DEFAULT_RAW_PATH: Path = Path("data/raw/dataset.csv")
DEFAULT_PROCESSED_PATH: Path = Path("data/processed/dataset_processed.csv")


def load_raw_data(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the headerless raw CSV with S1-S6 sensor channels and label column."""
    columns = [*SENSOR_COLS, LABEL_COL]
    df = pd.read_csv(path, header=None, names=columns)
    if df.shape[1] != len(columns):
        raise ValueError(f"Expected {len(columns)} columns, got {df.shape[1]}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows while preserving temporal order."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def assign_session_blocks(
    df: pd.DataFrame,
    label_col: str = LABEL_COL,
    session_col: str = SESSION_COL,
) -> pd.DataFrame:
    """Assign 1-based continuous session block IDs whenever the label changes across rows."""
    out = df.copy()
    out[session_col] = (out[label_col] != out[label_col].shift()).cumsum().astype(int)
    return out


def generate_features(
    df: pd.DataFrame,
    sensor_cols: Sequence[str] = SENSOR_COLS,
    session_col: str = SESSION_COL,
    rolling_windows: Sequence[int] = (3, 5),
    eps: float = 1e-8,
) -> pd.DataFrame:
    """Generate cross-sensor difference/ratio features and intra-session rolling statistics.

    Rolling statistics are grouped by ``session_col`` so values never leak across
    session block boundaries.
    """
    features: dict[str, pd.Series] = {}

    # Cross-sensor pairwise differences and ratios
    for col_a, col_b in combinations(sensor_cols, 2):
        features[f"{col_a}_minus_{col_b}"] = df[col_a] - df[col_b]
        features[f"{col_a}_div_{col_b}"] = df[col_a] / (df[col_b] + eps)

    # Intra-session rolling mean and std (ddof=0 avoids NaN on single-row windows)
    grouped = df.groupby(session_col, sort=False)
    for col in sensor_cols:
        series_group = grouped[col]
        for window in rolling_windows:
            rolled = series_group.rolling(window=window, min_periods=1)
            features[f"{col}_roll{window}_mean"] = rolled.mean().reset_index(level=0, drop=True)
            features[f"{col}_roll{window}_std"] = (
                rolled.std(ddof=0).fillna(0.0).reset_index(level=0, drop=True)
            )

    feature_df = pd.DataFrame(features, index=df.index)
    return pd.concat([df, feature_df], axis=1)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all model input feature column names (excluding label and session ID)."""
    excluded = {LABEL_COL, SESSION_COL}
    return [col for col in df.columns if col not in excluded]


def preprocess_dataset(
    input_path: str | Path = DEFAULT_RAW_PATH,
    output_path: str | Path | None = None,
    rolling_windows: Sequence[int] = (3, 5),
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Run full preprocessing: load, deduplicate, assign session IDs, and engineer features."""
    raw_df = load_raw_data(input_path)
    dedup_df = remove_duplicates(raw_df)
    blocked_df = assign_session_blocks(dedup_df)
    processed_df = generate_features(blocked_df, rolling_windows=rolling_windows)
    feature_cols = get_feature_columns(processed_df)

    stats = {
        "raw_rows": int(len(raw_df)),
        "duplicates_removed": int(len(raw_df) - len(dedup_df)),
        "processed_rows": int(len(processed_df)),
        "num_sessions": int(processed_df[SESSION_COL].nunique()),
        "num_features": int(len(feature_cols)),
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        processed_df.to_csv(out_path, index=False)

    return processed_df, feature_cols, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw sensor dataset.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH, help="Path to raw CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help="Path to save processed CSV.",
    )
    args = parser.parse_args()

    _, _, stats = preprocess_dataset(args.input, args.output)
    print(
        f"Preprocessed {stats['raw_rows']} raw rows -> {stats['processed_rows']} rows "
        f"({stats['duplicates_removed']} duplicates removed), "
        f"{stats['num_sessions']} session blocks, {stats['num_features']} features."
    )
    print(f"Saved processed dataset to {args.output}")


if __name__ == "__main__":
    main()
