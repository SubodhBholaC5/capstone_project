"""Bounded price scenarios and financial outputs."""

import math

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from price_pack_copilot.simulator.regression import DEMAND_FEATURES


class ForecastRequest(BaseModel):
    """Five editable model features and optional volume assumption."""

    model_config = ConfigDict(allow_inf_nan=False)

    product_id: str
    price: float = Field(gt=0)
    size_ml: int = Field(gt=0)
    package_type: str
    demand_index: float = Field(gt=0)
    assumed_units: float | None = Field(default=None, gt=0)


class ForecastResult(BaseModel):
    """Model prediction, selected volume and calculated money measures."""

    product_id: str
    price: float
    model_estimated_units: float
    units: float
    volume_source: str
    revenue: float
    total_cost: float
    simulated_profit: float
    margin_pct: float
    baseline_revenue: float
    baseline_profit: float
    baseline_margin_pct: float
    revenue_change_pct: float
    profit_change: float
    margin_change_pp: float
    assumptions: list[str]


def forecast(request: ForecastRequest, history: pd.DataFrame, model: object) -> ForecastResult:
    """Reject unsupported inputs and calculate outcomes from fitted demand."""
    product = history.loc[history["product_id"] == request.product_id]
    if product.empty:
        raise ValueError("Unknown product")
    if request.size_ml != int(product["size_ml"].iloc[0]) or request.package_type != product["package_type"].iloc[0]:
        raise ValueError("Size and package must match the selected historical product")
    if not float(product["price"].min()) <= request.price <= float(product["price"].max()):
        raise ValueError("Price is outside the observed range")
    if not float(product["demand_index"].min()) <= request.demand_index <= float(product["demand_index"].max()):
        raise ValueError("Demand index is outside the observed range")
    features = pd.DataFrame([{name: getattr(request, name) for name in DEMAND_FEATURES}])
    try:
        prediction = float(model.predict(features)[0])  # type: ignore[attr-defined]
    except Exception as error:
        raise ValueError(f"Model artifact is incompatible with forecast features: {error}") from error
    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError("Model prediction must be finite and positive")
    estimated = prediction
    units = request.assumed_units if request.assumed_units is not None else estimated
    if units <= 0:
        raise ValueError("Predicted volume must be positive")
    unit_cost = float(product["unit_cost"].iloc[0])
    fixed_cost = float(product["fixed_monthly_expenses"].iloc[0])
    reference_prices = sorted(product["price"].unique())
    baseline_price = float(reference_prices[len(reference_prices) // 2])
    reference_candidates = product.loc[product["price"] == baseline_price]
    reference = reference_candidates.loc[(reference_candidates["demand_index"] - request.demand_index).abs().idxmin()]
    baseline_units = float(reference["units_sold"])
    baseline_revenue = baseline_price * baseline_units
    baseline_profit = (baseline_price - unit_cost) * baseline_units - fixed_cost
    revenue = request.price * units
    total_cost = unit_cost * units + fixed_cost
    profit = revenue - total_cost
    return ForecastResult(
        product_id=request.product_id,
        price=request.price,
        model_estimated_units=estimated,
        units=units,
        volume_source="user assumption" if request.assumed_units is not None else "model estimate",
        revenue=revenue,
        total_cost=total_cost,
        simulated_profit=profit,
        margin_pct=100 * profit / revenue,
        baseline_revenue=baseline_revenue,
        baseline_profit=baseline_profit,
        baseline_margin_pct=100 * baseline_profit / baseline_revenue,
        revenue_change_pct=100 * (revenue - baseline_revenue) / baseline_revenue,
        profit_change=profit - baseline_profit,
        margin_change_pp=100 * profit / revenue - 100 * baseline_profit / baseline_revenue,
        assumptions=[
            "Illustrative labelled history; estimates are not validated causal price response.",
            "Baseline uses the middle distinct observed price and nearest observed demand index.",
            "Price and demand are each within observed product ranges; their joint combination may be sparsely observed.",
            "Unit cost and fixed monthly expenses remain constant; taxes and inventory constraints are excluded.",
        ],
    )
