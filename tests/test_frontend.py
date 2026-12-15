from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from price_pack_copilot.models import Catalog


def test_api_unavailable_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: Any, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.Client, "request", unavailable)
    app = AppTest.from_file(Path("src/price_pack_copilot/frontend.py").resolve(), default_timeout=60).run()
    assert not app.exception
    assert "Cannot load calibration" in app.error[0].value


def test_ui_shows_two_modes_reference_and_forecast(catalog: Catalog, monkeypatch: pytest.MonkeyPatch) -> None:
    product_metadata = [
        {
            "product_id": "demo_330ml_6pk",
            "size_ml": 330,
            "package_type": "can_6",
            "min_price": 8.5,
            "max_price": 11.0,
            "min_demand": 0.9,
            "max_demand": 1.1,
        }
    ]
    forecast_result = {
        "product_id": "demo_330ml_6pk",
        "volume_source": "model estimate",
        "units": 9900,
        "model_estimated_units": 9900,
        "revenue": 99000,
        "revenue_change_pct": 0,
        "simulated_profit": 19600,
        "profit_change": 0,
        "margin_pct": 19.8,
        "margin_change_pp": 0,
        "baseline_revenue": 99000,
        "baseline_profit": 19600,
        "baseline_margin_pct": 19.8,
        "total_cost": 79400,
        "assumptions": ["Synthetic data"],
    }

    def respond(self: httpx.Client, method: str, path: str, **kwargs: Any) -> httpx.Response:
        body: Any = catalog.model_dump(mode="json")
        if path == "/forecast/products":
            body = product_metadata
        if path == "/workflow":
            body = {"mode": "deterministic", "result": forecast_result, "conclusion": "Synthetic estimate."}
        return httpx.Response(200, json=body, request=httpx.Request(method, f"http://test{path}"))

    monkeypatch.setattr(httpx.Client, "request", respond)
    app = AppTest.from_file(Path("src/price_pack_copilot/frontend.py").resolve(), default_timeout=60).run()
    assert not app.exception
    assert [option for option in app.radio[0].options] == ["Deterministic simulator", "Ask AI"]
    assert any("User Guide" in item.value for item in app.subheader)
    assert any("Key terminologies" in item.value for item in app.markdown)
    assert any("Assumptions" in item.value for item in app.markdown)
    assert any("Example" in item.value for item in app.markdown)
    assert any("Explore a scenario" in item.value for item in app.markdown)
    assert app.expander[0].label == "How to read this simulator"
    assert any("linear regression" in item.value for item in app.markdown)
    assert "historical product" in app.selectbox[0].help
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 3
