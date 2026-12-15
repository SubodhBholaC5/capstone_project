"""Train demand regression from labelled monthly history."""

import csv
import math
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DEMAND_FEATURES = ["product_id", "price", "demand_index"]
TARGET = "units_sold"
PRODUCT_METADATA = ["size_ml", "package_type"]
FINANCIAL_INPUTS = ["unit_cost", "fixed_monthly_expenses"]
REQUIRED_COLUMNS = DEMAND_FEATURES + PRODUCT_METADATA + [TARGET] + FINANCIAL_INPUTS
PREDICTOR_GROUP = DEMAND_FEATURES
# Keep the current serving model's inputs unchanged during data preparation.
FEATURES = ["product_id", "price", "size_ml", "package_type", "demand_index"]


def load_history(path: Path) -> pd.DataFrame:
    """Read and validate labelled CSV or Excel observations.

    Exact duplicate rows are preserved: without a row identifier or period, identical
    records may be legitimate repeated observations. They are grouped together by
    ``split_history`` so copies cannot leak across partitions.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as source:
            history = pd.DataFrame(list(csv.DictReader(source)))
    elif suffix in {".xlsx", ".xlsm"}:
        history = pd.read_excel(path, sheet_name="in")
    else:
        raise ValueError("History must be a CSV or Excel workbook (.xlsx/.xlsm)")
    if history.empty or not set(REQUIRED_COLUMNS).issubset(history.columns):
        raise ValueError(f"History must contain columns: {sorted(REQUIRED_COLUMNS)}")
    history = history[REQUIRED_COLUMNS].copy()
    if history.isna().any().any():
        raise ValueError("History contains missing values")
    if not history["product_id"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("product_id values must be nonempty text")
    if not history["package_type"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("package_type values must be nonempty text")
    numeric = ["price", "size_ml", "demand_index", TARGET, *FINANCIAL_INPUTS]
    for column in numeric:
        converted = pd.to_numeric(history[column], errors="raise")
        if not converted.map(lambda value: math.isfinite(float(value))).all():
            raise ValueError(f"{column} must contain finite numerical values")
        history[column] = converted
    if not history["size_ml"].map(lambda value: float(value).is_integer()).all():
        raise ValueError("size_ml values must be whole-number pack sizes")
    if (history[["price", "size_ml", "demand_index"]] <= 0).any().any():
        raise ValueError("Price, pack size and demand index must be positive")
    if (history[[TARGET, *FINANCIAL_INPUTS]] < 0).any().any():
        raise ValueError("Sales quantities and costs must be nonnegative")
    consistent = [*PRODUCT_METADATA, *FINANCIAL_INPUTS]
    inconsistent = history.groupby("product_id", dropna=False)[consistent].nunique(dropna=False).gt(1)
    if inconsistent.any().any():
        details = inconsistent.columns[inconsistent.any()].tolist()
        raise ValueError(f"Product metadata and financial inputs must be consistent within product: {details}")
    return history


def split_history(
    history: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible grouped split with no predictor tuple in both sets.

    Groups are defined by product_id, price, and demand_index. Exact duplicate
    observations and distinct labels for the same predictors therefore stay together.
    A group-level split can only approximate the requested test fraction.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between zero and one")
    if not set(PREDICTOR_GROUP).issubset(history.columns):
        raise ValueError(f"History must contain split features: {PREDICTOR_GROUP}")
    groups = pd.util.hash_pandas_object(history[PREDICTOR_GROUP], index=False).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(history, groups=groups))
    train, test = history.iloc[train_idx].copy(), history.iloc[test_idx].copy()
    train_products, test_products = set(train["product_id"]), set(test["product_id"])
    if (
        train.empty
        or test.empty
        or train_products != set(history["product_id"])
        or test_products != set(history["product_id"])
    ):
        raise ValueError("Grouped split must be nonempty and represent every product in both partitions")
    train_groups = set(map(tuple, train[PREDICTOR_GROUP].drop_duplicates().to_numpy()))
    test_groups = set(map(tuple, test[PREDICTOR_GROUP].drop_duplicates().to_numpy()))
    if train_groups & test_groups:
        raise RuntimeError("Predictor groups overlap between training and testing")
    return train, test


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
