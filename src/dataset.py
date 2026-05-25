import pandas as pd
import numpy as np


def validate_upload(file) -> None:
    if file is None:
        raise ValueError("No file uploaded.")
    if not file.name.endswith(".csv"):
        raise ValueError("Only .csv files are supported.")


def load_dataframe(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    if len(df) < 10:
        raise ValueError(f"Dataset too small — minimum 10 rows required, got {len(df)}.")
    return df


def get_summary(df: pd.DataFrame, target_col: str) -> dict:
    missing = int(df.isnull().sum().sum())
    classes = df[target_col].dropna().unique().tolist()
    if len(classes) < 2:
        raise ValueError("Target column must have at least 2 unique classes.")
    if len(classes) > 20:
        pass  # warning shown in UI
    df_clean = df.dropna()
    dropped = len(df) - len(df_clean)
    return {
        "rows": len(df_clean),
        "original_rows": len(df),
        "classes": classes,
        "class_count": len(classes),
        "missing": missing,
        "dropped": dropped,
    }


def preprocess(df: pd.DataFrame, target_col: str):
    df_clean = df.dropna()
    feature_cols = [c for c in df_clean.columns if c != target_col]
    X = df_clean[feature_cols].values.astype(float)
    y = df_clean[target_col].values
    class_labels = sorted(df_clean[target_col].unique().tolist(), key=str)
    return X, y, feature_cols, class_labels
