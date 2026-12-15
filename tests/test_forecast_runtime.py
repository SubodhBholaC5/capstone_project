from pathlib import Path

import numpy as np
import pytest

from price_pack_copilot.integration.runtime import load_runtime
from price_pack_copilot.simulator.forecast import ForecastRequest, forecast
from price_pack_copilot.simulator.model_artifact import load_model_artifact
from price_pack_copilot.simulator.regression import DEMAND_FEATURES, load_history

DATA = Path("datasets/price_volume_history_5000.xlsx")
ARTIFACT = Path("models/price_volume_common_linear.joblib")


@pytest.fixture(scope="module")
def runtime():
    return load_runtime(DATA, ARTIFACT)


@pytest.mark.parametrize(
    ("product", "price", "size", "package", "demand"),
    [("demo_330ml_6pk", 9.7, 330, "can_6", 1.0), ("demo_500ml_4pk", 12.0, 500, "bottle_4", 1.0)],
)
def test_forecast_uses_persisted_model_for_both_products(runtime, product, price, size, package, demand):
    history, model = runtime
    req = ForecastRequest(product_id=product, price=price, size_ml=size, package_type=package, demand_index=demand)
    first = forecast(req, history, model)
    second = forecast(req, history, model)
    direct = model.predict(
        __import__("pandas").DataFrame([{"product_id": product, "price": price, "demand_index": demand}])
    )[0]
    assert first.model_estimated_units == pytest.approx(direct)
    assert first == second
    assert first.units > 0


def test_forecast_boundaries_unknown_metadata_and_nonfinite_inputs(runtime):
    history, model = runtime
    row = history.loc[history.product_id == "demo_330ml_6pk"].iloc[0]
    for price in [8.5, 11.0]:
        assert forecast(
            ForecastRequest(
                product_id=row.product_id, price=price, size_ml=330, package_type="can_6", demand_index=1.0
            ),
            history,
            model,
        )
    for field, value in [("price", 8.49), ("price", 11.01), ("demand_index", 0.89), ("demand_index", 1.11)]:
        params = dict(product_id=row.product_id, price=9.7, size_ml=330, package_type="can_6", demand_index=1.0)
        params[field] = value
        with pytest.raises(ValueError, match="outside the observed range"):
            forecast(ForecastRequest(**params), history, model)
    with pytest.raises(ValueError, match="Unknown product"):
        forecast(
            ForecastRequest(product_id="unknown", price=9, size_ml=330, package_type="can_6", demand_index=1),
            history,
            model,
        )
    with pytest.raises(ValueError, match="Size and package"):
        forecast(
            ForecastRequest(product_id=row.product_id, price=9.7, size_ml=500, package_type="can_6", demand_index=1),
            history,
            model,
        )
    with pytest.raises(Exception):
        ForecastRequest(
            product_id=row.product_id, price=float("nan"), size_ml=330, package_type="can_6", demand_index=1
        )


def test_override_and_financial_formulas(runtime):
    history, model = runtime
    result = forecast(
        ForecastRequest(
            product_id="demo_500ml_4pk",
            price=12.0,
            size_ml=500,
            package_type="bottle_4",
            demand_index=1.0,
            assumed_units=1000,
        ),
        history,
        model,
    )
    assert result.volume_source == "user assumption"
    assert result.units == 1000
    assert result.revenue == 12000
    assert result.total_cost == 7 * 1000 + 15000
    assert result.simulated_profit == result.revenue - result.total_cost
    assert result.margin_pct == pytest.approx(100 * result.simulated_profit / result.revenue)


def test_runtime_rejects_missing_artifact_and_artifact_dataset_mismatch(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_runtime(DATA, tmp_path / "missing.joblib")
    history, model = load_model_artifact(ARTIFACT)
    import joblib

    mismatched = tmp_path / "mismatch.joblib"
    joblib.dump(
        {
            "model": model,
            "metadata": {
                "artifact_format_version": 1,
                "dataset_sha256": "bad",
                "training_record_count": 5000,
                "feature_names": DEMAND_FEATURES,
                "supported_ranges_by_product": {"demo_330ml_6pk": {}, "demo_500ml_4pk": {}},
            },
        },
        mismatched,
    )
    with pytest.raises(ValueError, match="checksum does not match"):
        load_runtime(DATA, mismatched)


def test_runtime_rejects_corrupt_artifact(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not load model artifact"):
        load_runtime(DATA, bad)
