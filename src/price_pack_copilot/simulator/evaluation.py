"""Grouped cross-validation and holdout evaluation for demand models.

This module is an offline Phase 4 workflow. It is not imported by the serving API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from price_pack_copilot.simulator.regression import DEMAND_FEATURES, TARGET

COMMON = "common_linear"
INTERACTIONS = "product_interactions"
SEPARATE = "separate_products"
MEAN_BASELINE = "product_mean_baseline"
MODEL_NAMES = (COMMON, INTERACTIONS, SEPARATE, MEAN_BASELINE)
PRODUCT_FEATURES = ["product_id"]
NUMERIC_FEATURES = ["price", "demand_index"]


def _product_interactions(x: np.ndarray) -> np.ndarray:
    """Add product-specific price and demand slopes to preprocessed columns."""
    values = np.asarray(x, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected a product indicator and two scaled numeric columns")
    product = values[:, 0]
    price = values[:, 1]
    demand = values[:, 2]
    return np.column_stack((values, product * price, product * demand))


@dataclass(frozen=True)
class CrossValidationResult:
    """Fold-aggregated metrics and out-of-fold predictions for each candidate."""

    metrics: pd.DataFrame
    predictions: dict[str, pd.DataFrame]


def _shared_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("product", OneHotEncoder(drop="first", handle_unknown="error", sparse_output=False), PRODUCT_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def build_common_model(with_interactions: bool = False) -> Pipeline:
    """Build a shared linear model with fold-fitted encoding and scaling."""
    steps: list[tuple[str, Any]] = [("preprocessing", _shared_preprocessor())]
    if with_interactions:
        steps.append(("interactions", FunctionTransformer(_product_interactions, validate=True)))
    steps.append(("regression", LinearRegression()))
    return Pipeline(steps)


def build_product_model() -> Pipeline:
    """Build one product's linear model with product-local fitted scaling."""
    preprocessing = ColumnTransformer(
        [("numeric", StandardScaler(), NUMERIC_FEATURES)],
        remainder="drop",
    )
    return Pipeline([("preprocessing", preprocessing), ("regression", LinearRegression())])


def _group_ids(frame: pd.DataFrame) -> np.ndarray:
    """Return stable group IDs for exact model predictor combinations."""
    return cast(np.ndarray, pd.util.hash_pandas_object(frame[DEMAND_FEATURES], index=False).to_numpy())


def _check_product_coverage(train: pd.DataFrame, validation: pd.DataFrame) -> None:
    products = set(train["product_id"])
    if products != set(validation["product_id"]):
        raise ValueError("Every grouped cross-validation fold must contain every product in train and validation")


def fit_candidate(history: pd.DataFrame, name: str) -> Any:
    """Fit one candidate on the supplied training partition only."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown candidate model: {name}")
    x = history[DEMAND_FEATURES]
    y = history[TARGET]
    if name == COMMON:
        return build_common_model().fit(x, y)
    if name == INTERACTIONS:
        return build_common_model(with_interactions=True).fit(x, y)
    if name == SEPARATE:
        return {
            product: build_product_model().fit(rows[NUMERIC_FEATURES], rows[TARGET])
            for product, rows in history.groupby("product_id", sort=True)
        }
    return history.groupby("product_id")[TARGET].mean().to_dict()


def predict_candidate(model: Any, name: str, features: pd.DataFrame) -> np.ndarray:
    """Predict sales while routing separate models and the mean baseline by product."""
    if name in (COMMON, INTERACTIONS):
        predictions = np.asarray(model.predict(features[DEMAND_FEATURES]), dtype=float)
    elif name == SEPARATE:
        predictions = np.empty(len(features), dtype=float)
        for product, positions in features.groupby("product_id", sort=False).groups.items():
            if product not in model:
                raise ValueError(f"No fitted product model for {product}")
            offsets = features.index.get_indexer(positions)
            predictions[offsets] = model[product].predict(features.loc[positions, NUMERIC_FEATURES])
    elif name == MEAN_BASELINE:
        predictions = features["product_id"].map(model).to_numpy(dtype=float)
        if np.isnan(predictions).any():
            raise ValueError("Mean baseline has no training mean for a product")
    else:
        raise ValueError(f"Unknown candidate model: {name}")
    return predictions


def regression_metrics(actual: pd.Series | np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate standard volume error metrics in the original units."""
    actual_values = np.asarray(actual, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual_values, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted))),
        "r2": float(r2_score(actual_values, predicted)),
    }


def grouped_cross_validate(training: pd.DataFrame, n_splits: int = 5) -> CrossValidationResult:
    """Compare all candidates using deterministic grouped out-of-fold predictions.

    GroupKFold's unshuffled partitioning is deterministic for fixed row order; no
    test-set rows are accepted by this function.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    groups = _group_ids(training)
    splitter = GroupKFold(n_splits=n_splits)
    oof: dict[str, list[dict[str, Any]]] = {name: [] for name in MODEL_NAMES}
    for train_positions, validation_positions in splitter.split(training, training[TARGET], groups):
        fit_rows = training.iloc[train_positions]
        validation_rows = training.iloc[validation_positions]
        _check_product_coverage(fit_rows, validation_rows)
        train_keys = set(map(tuple, fit_rows[DEMAND_FEATURES].drop_duplicates().to_numpy()))
        validation_keys = set(map(tuple, validation_rows[DEMAND_FEATURES].drop_duplicates().to_numpy()))
        if train_keys & validation_keys:
            raise RuntimeError("Predictor groups overlap between cross-validation training and validation")
        for name in MODEL_NAMES:
            fitted = fit_candidate(fit_rows, name)
            predicted = predict_candidate(fitted, name, validation_rows[DEMAND_FEATURES])
            for position, actual, prediction, product in zip(
                validation_positions,
                validation_rows[TARGET].to_numpy(),
                predicted,
                validation_rows["product_id"].to_numpy(),
                strict=True,
            ):
                oof[name].append(
                    {
                        "position": int(position),
                        "actual": float(actual),
                        "predicted": float(prediction),
                        "product_id": product,
                    }
                )
    prediction_frames: dict[str, pd.DataFrame] = {}
    metric_rows: list[dict[str, Any]] = []
    for name, records in oof.items():
        predictions = pd.DataFrame.from_records(records).sort_values("position").reset_index(drop=True)
        prediction_frames[name] = predictions
        metric_rows.append(
            {"model": name, "segment": "overall", **regression_metrics(predictions.actual, predictions.predicted)}
        )
        for product, rows in predictions.groupby("product_id", sort=True):
            metric_rows.append({"model": name, "segment": product, **regression_metrics(rows.actual, rows.predicted)})
    return CrossValidationResult(pd.DataFrame(metric_rows), prediction_frames)


def select_model(cv: CrossValidationResult) -> str:
    """Select by equal-weight product MAE, with simpler models winning ties."""
    product_metrics = cv.metrics.loc[cv.metrics.segment != "overall"]
    scores = product_metrics.groupby("model").mae.mean()
    tie_order = [MEAN_BASELINE, COMMON, INTERACTIONS, SEPARATE]
    return min(tie_order, key=lambda name: (float(scores[name]), tie_order.index(name)))


def monotonicity_diagnostics(model: Any, name: str, training: pd.DataFrame, points: int = 30) -> pd.DataFrame:
    """Check average predicted direction over each product's training feature ranges."""
    rows: list[dict[str, Any]] = []
    for product, product_rows in training.groupby("product_id", sort=True):
        prices = np.linspace(product_rows.price.min(), product_rows.price.max(), points)
        demands = np.linspace(product_rows.demand_index.min(), product_rows.demand_index.max(), points)
        median_price = float(product_rows.price.median())
        median_demand = float(product_rows.demand_index.median())
        price_grid = pd.DataFrame({"product_id": product, "price": prices, "demand_index": median_demand})
        demand_grid = pd.DataFrame({"product_id": product, "price": median_price, "demand_index": demands})
        price_predictions = predict_candidate(model, name, price_grid)
        demand_predictions = predict_candidate(model, name, demand_grid)
        rows.append(
            {
                "product_id": product,
                "price_increase_sales_nonincreasing": bool(np.all(np.diff(price_predictions) <= 1e-8)),
                "demand_increase_sales_nondecreasing": bool(np.all(np.diff(demand_predictions) >= -1e-8)),
                "price_slope_units_per_price": float(
                    (price_predictions[-1] - price_predictions[0]) / (prices[-1] - prices[0])
                ),
                "demand_slope_units_per_index": float(
                    (demand_predictions[-1] - demand_predictions[0]) / (demands[-1] - demands[0])
                ),
            }
        )
    return pd.DataFrame(rows)
