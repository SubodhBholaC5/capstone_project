"""Bounded price scenarios and financial outputs."""

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from price_pack_copilot.simulator.regression import FEATURES


class ForecastRequest(BaseModel):
    """Five editable model features and optional volume assumption."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    product_id: str
    price: float = Field(gt=0)
    size_ml: int = Field(gt=0)
    package_type: str
    demand_index: float = Field(gt=0)
    assumed_units: float | None = Field(default=None, gt=0)


class ForecastResult(BaseModel):
    """Model prediction, selected volume and calculated money measures."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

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


def baseline_price_for_product(product: pd.DataFrame) -> float:
    """Use $10 when observed for the product, otherwise its middle observed price."""
    prices = sorted(product["price"].unique())
    if float(prices[0]) <= 10.0 <= float(prices[-1]):
        return 10.0
    return float(prices[len(prices) // 2])


def forecast(request: ForecastRequest, history: pd.DataFrame, model: Pipeline) -> ForecastResult:
    """Reject unsupported inputs and calculate outcomes from fitted demand."""
    product = history.loc[history["product_id"] == request.product_id]
    if product.empty:
        raise ValueError("Unknown product")
    if request.size_ml != int(product["size_ml"].iloc[0]) or request.package_type != product["package_type"].iloc[0]:
        raise ValueError("Size and package must match the selected historical product")
    if not product["price"].min() <= request.price <= product["price"].max():
        raise ValueError("Price is outside the observed range")
    if not product["demand_index"].min() <= request.demand_index <= product["demand_index"].max():
        raise ValueError("Demand index is outside the observed range")
    features = pd.DataFrame([{name: getattr(request, name) for name in FEATURES}])
    estimated = max(0.0, float(model.predict(features)[0]))
    units = request.assumed_units if request.assumed_units is not None else estimated
    if units <= 0:
        raise ValueError("Predicted volume must be positive")
    unit_cost = float(product["unit_cost"].iloc[0])
    fixed_cost = float(product["fixed_monthly_expenses"].iloc[0])
    reference_price = baseline_price_for_product(product)
    reference_candidates = product.loc[product["price"] == reference_price]
    reference = reference_candidates.loc[(reference_candidates["demand_index"] - request.demand_index).abs().idxmin()]
    baseline_price = float(reference["price"])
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
            "Synthetic monthly history; estimates are illustrative.",
            "Baseline is the nearest historical demand observation.",
            "Unit cost and fixed monthly expenses remain constant; taxes and inventory constraints are excluded.",
        ],
    )
