import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict
from .model import MLPRegressor

def load_artifacts(preprocessing_json_path: str, model_path: str):
    with open(preprocessing_json_path, "r") as f:
        prep = json.load(f)
    feature_cols = prep["feature_cols"]
    output_activation = torch.sigmoid if prep.get("use_sigmoid") else None
    model = MLPRegressor(in_dim=len(feature_cols), output_activation=output_activation)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state); model.eval()
    return model, prep

def preprocess_for_inference(df: pd.DataFrame, prep: Dict) -> np.ndarray:
    df = df.copy()

    # quick impute
    for c in prep["scaler_cols"]:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median())
    for c in prep["cat_cols"]:
        if c in df.columns:
            mode_val = df[c].mode().iloc[0] if not df[c].mode().empty else "Unknown"
            df[c] = df[c].fillna(mode_val)

    # fixed one-hot
    for c, cats in prep["cat_categories"].items():
        if c not in df.columns:
            df[c] = "Unknown"
        df[c] = df[c].astype(str)
        for lev in cats:
            df[f"{c}__{lev}"] = (df[c] == lev).astype(float)
    df = df.drop(columns=prep["cat_cols"], errors="ignore")

    # ensure exact feature set/order
    for col in prep["feature_cols"]:
        if col not in df.columns:
            df[col] = 0.0
    df = df[prep["feature_cols"]]
    return df.values.astype(np.float32)

def predict_satisfaction(df: pd.DataFrame, preprocessing_json_path: str, model_path: str):
    model, prep = load_artifacts(preprocessing_json_path, model_path)
    X = preprocess_for_inference(df, prep)
    with torch.no_grad():
        y = model(torch.tensor(X)).numpy().reshape(-1)
    return y
