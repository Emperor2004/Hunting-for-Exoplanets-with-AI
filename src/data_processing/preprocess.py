"""Data loading and preprocessing utilities for exoplanet detection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET = DATA_DIR / "kepler_koi.csv"

BASE_FEATURE_COLUMNS = [
    "koi_period",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_duration",
    "koi_impact",
    "koi_incl",
    "koi_srad",
    "koi_smass",
    "koi_steff",
]

ENGINEERED_FEATURE_COLUMNS = [
    "transit_depth_fraction",
    "radius_to_star_ratio",
    "density_proxy",
    "duration_period_ratio",
]

FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS

TARGET_COLUMN = "koi_disposition"
POSITIVE_CLASS = "CONFIRMED"


def load_data(data_path: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Load the canonical training dataset."""

    dataset_path = Path(data_path) if data_path else DEFAULT_DATASET
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    return pd.read_csv(dataset_path, comment="#", skip_blank_lines=True)


def engineer_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create stable numerical features from the Kepler KOI catalog."""

    df = dataframe.copy()

    for column in BASE_FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan

    safe_srad = df["koi_srad"].replace(0, np.nan)
    safe_period = df["koi_period"].replace(0, np.nan)
    safe_smass = df["koi_smass"].replace(0, np.nan)

    df["transit_depth_fraction"] = df["koi_depth"] / 1_000_000.0
    df["radius_to_star_ratio"] = df["koi_prad"] / safe_srad
    df["density_proxy"] = safe_smass / np.power(safe_srad, 3)
    df["duration_period_ratio"] = df["koi_duration"] / safe_period

    return df.replace([np.inf, -np.inf], np.nan)


def preprocess_data(
    dataframe: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, RobustScaler]:
    """Convert a raw dataframe into model-ready tensors and labels."""

    selected_columns = list(feature_columns or FEATURE_COLUMNS)
    engineered = engineer_features(dataframe)

    X = engineered[selected_columns].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    if TARGET_COLUMN not in engineered.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from the dataset.")

    y = (engineered[TARGET_COLUMN].astype(str).str.upper() == POSITIVE_CLASS).astype(int).to_numpy()

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    X_scaled = X_scaled.reshape((X_scaled.shape[0], X_scaled.shape[1], 1))

    return X_scaled, y.astype(np.float32), scaler


def load_and_preprocess_data(
    data_path: str | os.PathLike[str] | None = None,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
    persist: bool = True,
) -> Dict[str, Any]:
    """Load data, create engineered features, and split into train/val/test sets."""

    dataframe = load_data(data_path)
    X, y, scaler = preprocess_data(dataframe)

    validation_fraction_of_holdout = validation_size / (test_size + validation_size)

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=test_size + validation_size,
        random_state=random_state,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_holdout,
        y_holdout,
        test_size=1 - validation_fraction_of_holdout,
        random_state=random_state,
        stratify=y_holdout,
    )

    splits: Dict[str, Any] = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "input_shape": X_train.shape[1:],
        "feature_columns": FEATURE_COLUMNS,
        "scaler": scaler,
        "source_rows": len(dataframe),
    }

    if persist:
        for key in ("X_train", "X_val", "X_test", "y_train", "y_val", "y_test"):
            np.save(DATA_DIR / f"{key}.npy", splits[key])

    return splits
