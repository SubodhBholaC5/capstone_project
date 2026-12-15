"""Train demand regression from labelled monthly history."""

import csv
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["product_id", "price", "size_ml", "package_type", "demand_index"]
REQUIRED = set(FEATURES + ["units_sold", "unit_cost", "fixed_monthly_expenses"])


def load_history(path: Path) -> pd.DataFrame:
    """Read and validate labelled monthly observations."""
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or not REQUIRED.issubset(rows[0]):
        raise ValueError(f"History must contain columns: {sorted(REQUIRED)}")
    history = pd.DataFrame(rows)
    for column in ("price", "size_ml", "demand_index", "units_sold", "unit_cost", "fixed_monthly_expenses"):
        history[column] = pd.to_numeric(history[column], errors="raise")
    if history[FEATURES + ["units_sold", "unit_cost", "fixed_monthly_expenses"]].isna().any().any():
        raise ValueError("History contains missing values")
    if (history[["price", "size_ml", "demand_index", "units_sold"]] <= 0).any().any():
        raise ValueError("Price, size, demand and units must be positive")
    if (history[["unit_cost", "fixed_monthly_expenses"]] < 0).any().any():
        raise ValueError("Costs must be nonnegative")
    return history


def train_volume_model(history: pd.DataFrame) -> Pipeline:
    """Fit a linear regression with categorical product and package features."""
    if len(history) < 10:
        raise ValueError("At least ten labelled observations are required")
    preprocessing = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="error"), ["product_id", "package_type"])],
        remainder="passthrough",
    )
    model = Pipeline([("features", preprocessing), ("regression", LinearRegression())])
    model.fit(history[FEATURES], history["units_sold"])
    return model
