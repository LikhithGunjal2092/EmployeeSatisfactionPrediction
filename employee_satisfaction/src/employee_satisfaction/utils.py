import numpy as np
import torch
import pandas as pd
from typing import Tuple, List
import re

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_val_test_split(df: pd.DataFrame, test_frac=0.15, val_frac=0.15, random_state=42):
    idx = np.random.RandomState(random_state).permutation(len(df))
    n_test = int(len(df) * test_frac)
    n_val = int(len(df) * val_frac)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test+n_val]
    train_idx = idx[n_test+n_val:]
    return (df.iloc[train_idx].reset_index(drop=True),
            df.iloc[val_idx].reset_index(drop=True),
            df.iloc[test_idx].reset_index(drop=True))

def infer_column_types(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    num_cols, cat_cols = [], []
    for c in df.columns:
        if c == target: 
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)
    return num_cols, cat_cols


# Columns we will never use for modeling
DEFAULT_IGNORE_COLS = ["empid", "employee_id", "emp_id", "id"]

def find_identifier_like_columns(df, target, extra_ignores=None, max_ratio_unique=0.9):
    """
    Heuristic: drop columns that look like identifiers:
    - name hints (id, empid, employee_id, etc.)
    - very high uniqueness ratio (>= max_ratio_unique), excluding the target
    """
    ignore = set([c.lower() for c in (extra_ignores or [])] + DEFAULT_IGNORE_COLS)
    drop = set()

    for c in df.columns:
        if c == target:
            continue
        cl = c.lower()
        if cl in ignore or re.search(r"\b(id|empid|employee[_]?id)\b", cl):
            drop.add(c)
            continue
        # high-cardinality uniqueness test (skip non-hashable dtypes automatically by try/except)
        try:
            ratio = df[c].nunique(dropna=True) / max(1, len(df))
            if ratio >= max_ratio_unique:
                drop.add(c)
        except Exception:
            pass
    return sorted(drop)
