import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

class StandardScalerNP:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None
        self.cols_ = None
    def fit(self, df: pd.DataFrame, cols: List[str]):
        self.cols_ = cols
        X = df[cols].astype(float).to_numpy()
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self
    def transform(self, df: pd.DataFrame):
        X = df[self.cols_].astype(float).to_numpy()
        X = (X - self.mean_) / self.scale_
        out = df.copy()
        out[self.cols_] = X
        return out
    def fit_transform(self, df: pd.DataFrame, cols: List[str]):
        self.fit(df, cols)
        return self.transform(df)

def basic_impute(df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else "Unknown")
    return df

def one_hot_encode(train_df, val_df, test_df, cat_cols: List[str]):
    categories: Dict[str, List[str]] = {}
    for c in cat_cols:
        categories[c] = sorted(train_df[c].astype(str).unique().tolist())
    def transform(df: pd.DataFrame):
        df = df.copy()
        for c in cat_cols:
            df[c] = df[c].astype(str)
        for c in cat_cols:
            for lev in categories[c]:
                df[f"{c}__{lev}"] = (df[c] == lev).astype(float)
        return df.drop(columns=cat_cols)
    return transform(train_df), transform(val_df), transform(test_df), categories

def save_prep(path: str, num_cols, cat_cols, cat_categories, feature_cols,
              scaler: StandardScalerNP, target_range, use_sigmoid: bool,
              ignored_cols=None):
    with open(path, "w") as f:
        json.dump({
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "cat_categories": cat_categories,
            "feature_cols": feature_cols,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "scaler_cols": scaler.cols_,
            "target_range": list(target_range),
            "use_sigmoid": use_sigmoid,
            "ignored_cols": list(ignored_cols or [])
        }, f, indent=2)


def load_prep(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)

def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan).fillna(1.0)

def add_basic_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a small set of non-linear interactions that help capture workload dynamics.
    Only creates features that have their source columns in the dataframe.
    """
    df = df.copy()

    # Hours × projects (captures cumulative workload)
    if {"average_monthly_hours", "number_project"}.issubset(df.columns):
        df["avg_hours_x_num_projects"] = df["average_monthly_hours"] * df["number_project"]
        df["hours_per_project"] = _safe_div(df["average_monthly_hours"], df["number_project"])

    # Evaluation × hours (high effort with high eval)
    if {"last_evaluation", "average_monthly_hours"}.issubset(df.columns):
        df["eval_x_hours"] = df["last_evaluation"] * df["average_monthly_hours"]

    # Tenure × projects (sustained workload)
    if {"time_spend_company", "number_project"}.issubset(df.columns):
        df["tenure_x_projects"] = df["time_spend_company"] * df["number_project"]

    return df