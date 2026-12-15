from pathlib import Path

import pytest

from price_pack_copilot.integration.runtime import load_runtime
from price_pack_copilot.simulator.forecast import ForecastRequest, forecast
from price_pack_copilot.simulator.regression import load_history


@pytest.fixture
def trained_history():
    return load_runtime(
        Path("datasets/price_volume_history_5000.xlsx"), Path("models/price_volume_common_linear.joblib")
    )


def test_forecast_calculates_money_from_predicted_units(trained_history):
    history, model = trained_history
    result = forecast(
        ForecastRequest(product_id="demo_330ml_6pk", price=10, size_ml=330, package_type="can_6", demand_index=1),
        history,
        model,
    )
    assert result.model_estimated_units > 0
    assert result.revenue == pytest.approx(result.price * result.units)
    assert result.simulated_profit == pytest.approx(result.revenue - result.total_cost)


def test_out_of_range_price_is_rejected(trained_history):
    history, model = trained_history
    with pytest.raises(ValueError, match="observed range"):
        forecast(
            ForecastRequest(product_id="demo_330ml_6pk", price=20, size_ml=330, package_type="can_6", demand_index=1),
            history,
            model,
        )
