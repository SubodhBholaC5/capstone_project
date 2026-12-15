from pathlib import Path

import pytest

from price_pack_copilot.simulator.forecast import ForecastRequest, forecast
from price_pack_copilot.simulator.regression import load_history, train_volume_model


@pytest.fixture
def trained_history():
    history = load_history(Path("data/raw/price_volume_history_5000.csv"))
    return history, train_volume_model(history)


def test_forecast_calculates_money_from_predicted_units(trained_history):
    history, model = trained_history
    result = forecast(
        ForecastRequest(product_id="demo_330ml_6pk", price=10, size_ml=330, package_type="can_6", demand_index=1),
        history,
        model,
    )
    assert result.model_estimated_units == pytest.approx(10000, abs=50)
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
