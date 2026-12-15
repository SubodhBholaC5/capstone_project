from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from price_pack_copilot.insight.workflow import MAX_HISTORY_MESSAGES, WorkflowRequest, load_prompts, run_workflow
from price_pack_copilot.simulator.regression import load_history, train_volume_model


@pytest.fixture
def runtime() -> tuple[Any, Any, dict[str, str]]:
    history = load_history(Path("data/raw/price_volume_history_5000.csv"))
    return history, train_volume_model(history), load_prompts(Path("configs/base.yml"))


def test_deterministic_workflow_needs_no_model(runtime: tuple[Any, Any, dict[str, str]]) -> None:
    history, model, prompts = runtime
    request = WorkflowRequest(
        mode="deterministic",
        scenario={
            "product_id": "demo_330ml_6pk",
            "price": 10,
            "size_ml": 330,
            "package_type": "can_6",
            "demand_index": 1,
        },
    )
    response = run_workflow(request, history, model, prompts)
    assert response.result.units > 0
    assert "synthetic estimate" in response.conclusion.lower()


def test_nlp_tool_arguments_are_validated_and_history_is_forwarded(runtime: tuple[Any, Any, dict[str, str]]) -> None:
    history, model, prompts = runtime
    calls: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if "tools" in kwargs:
            tool = SimpleNamespace(
                function=SimpleNamespace(
                    name="extract_scenario",
                    arguments=(
                        '{"intent":"simulate_price_volume","scenario":'
                        '{"product_id":"demo_330ml_6pk","price":10,"size_ml":330,'
                        '"package_type":"can_6","demand_index":1}}'
                    ),
                )
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[tool]))])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Profit rises in this synthetic estimate."))]
        )

    recent = [{"role": "user", "content": "Earlier question"}]
    request = WorkflowRequest(mode="nlp", question="What if price is 10?", history=recent)
    response = run_workflow(request, history, model, prompts, "anthropic/test-model", fake_completion)
    assert response.mode == "nlp"
    assert response.scenario.price == 10
    assert calls[0]["messages"][1] == recent[0]
    assert "historical_baseline" in calls[1]["messages"][1]["content"]


def test_workflow_rejects_out_of_range_and_excess_history(runtime: tuple[Any, Any, dict[str, str]]) -> None:
    history, model, prompts = runtime
    with pytest.raises(ValueError, match="observed range"):
        run_workflow(
            WorkflowRequest(
                mode="deterministic",
                scenario={
                    "product_id": "demo_330ml_6pk",
                    "price": 20,
                    "size_ml": 330,
                    "package_type": "can_6",
                    "demand_index": 1,
                },
            ),
            history,
            model,
            prompts,
        )
    with pytest.raises(ValidationError):
        WorkflowRequest(
            mode="nlp", question="hi", history=[{"role": "user", "content": "x"}] * (MAX_HISTORY_MESSAGES + 1)
        )


def test_nlp_refuses_missing_tool_call(runtime: tuple[Any, Any, dict[str, str]]) -> None:
    history, model, prompts = runtime

    def no_tool_call(**kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None, content="Specify a price"))]
        )

    with pytest.raises(ValueError, match="supported scenario"):
        run_workflow(
            WorkflowRequest(mode="nlp", question="What happens?"),
            history,
            model,
            prompts,
            "anthropic/test-model",
            no_tool_call,
        )
