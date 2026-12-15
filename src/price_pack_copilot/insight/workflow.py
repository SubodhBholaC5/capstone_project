"""Session-aware LangGraph scenario workflow."""

import json
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict, cast

import pandas as pd
import yaml
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.pipeline import Pipeline

from price_pack_copilot.simulator.forecast import ForecastRequest, ForecastResult, forecast

MAX_HISTORY_MESSAGES = 5
Completion = Callable[..., Any]


class ChatMessage(BaseModel):
    """One recent user or assistant message."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class WorkflowRequest(BaseModel):
    """A deterministic scenario or one natural language turn."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["deterministic", "nlp"]
    scenario: ForecastRequest | None = None
    question: str | None = Field(default=None, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)

    @model_validator(mode="after")
    def validate_mode(self) -> "WorkflowRequest":
        if self.mode == "deterministic" and self.scenario is None:
            raise ValueError("Deterministic mode requires a scenario")
        if self.mode == "nlp" and not (self.question and self.question.strip()):
            raise ValueError("Natural language mode requires a question")
        return self


class ScenarioIntent(BaseModel):
    """Validated model-extracted intent and simulator arguments."""

    model_config = ConfigDict(extra="forbid")
    intent: Literal["simulate_price_volume"]
    scenario: ForecastRequest


class WorkflowResponse(BaseModel):
    """Validated scenario outcome and concise insight for the UI."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["deterministic", "nlp"]
    scenario: ForecastRequest
    result: ForecastResult
    conclusion: str = Field(min_length=1)


class WorkflowState(TypedDict, total=False):
    request: WorkflowRequest
    scenario: ForecastRequest
    result: ForecastResult
    conclusion: str


def load_prompts(path: Path) -> dict[str, str]:
    """Load required prompt sections from the versioned YAML file."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Prompt configuration must be a YAML mapping")
    prompts: dict[str, str] = {}
    for section in ("intent_extraction", "insight_generation"):
        content = document.get(section)
        if not isinstance(content, dict) or not isinstance(content.get("system"), str):
            raise ValueError(f"Missing system prompt in {section}")
        prompts[section] = content["system"]
    return prompts


def _available_products(history: pd.DataFrame) -> list[dict[str, object]]:
    products: list[dict[str, object]] = []
    for product_id, rows in history.groupby("product_id"):
        products.append(
            {
                "product_id": str(product_id),
                "size_ml": int(rows["size_ml"].iloc[0]),
                "package_type": str(rows["package_type"].iloc[0]),
                "min_price": float(rows["price"].min()),
                "max_price": float(rows["price"].max()),
                "min_demand": float(rows["demand_index"].min()),
                "max_demand": float(rows["demand_index"].max()),
            }
        )
    return products


def _deterministic_conclusion(result: ForecastResult) -> str:
    return (
        f"At {result.price:g} per pack and {result.units:,.0f} monthly packs ({result.volume_source}), "
        f"revenue changes {result.revenue_change_pct:+.1f}%, simulated profit changes "
        f"{result.profit_change:+,.0f}, and margin changes {result.margin_change_pp:+.1f} pp "
        "versus the historical baseline. This is a synthetic estimate."
    )


def run_workflow(
    request: WorkflowRequest,
    history: pd.DataFrame,
    model: Pipeline,
    prompts: dict[str, str],
    model_name: str = "",
    completion: Completion | None = None,
) -> WorkflowResponse:
    """Route a scenario or question through extraction, simulator and insight nodes."""
    if request.mode == "nlp" and (not model_name or completion is None):
        raise RuntimeError("Natural language mode requires a configured provider model and API key")

    def extract(state: WorkflowState) -> WorkflowState:
        current = state["request"]
        if current.mode == "deterministic":
            return {"scenario": cast(ForecastRequest, current.scenario)}
        instructions = prompts["intent_extraction"] + "\nSupported inputs: " + json.dumps(_available_products(history))
        messages: list[dict[str, str]] = [{"role": "system", "content": instructions}]
        messages.extend(message.model_dump() for message in current.history[-MAX_HISTORY_MESSAGES:])
        messages.append({"role": "user", "content": cast(str, current.question)})
        tool = {
            "type": "function",
            "function": {
                "name": "extract_scenario",
                "description": "Submit one scenario to the deterministic simulator.",
                "parameters": ScenarioIntent.model_json_schema(),
            },
        }
        response = cast(Completion, completion)(model=model_name, messages=messages, tools=[tool], tool_choice="auto")
        calls = response.choices[0].message.tool_calls or []
        if len(calls) != 1 or calls[0].function.name != "extract_scenario":
            raise ValueError("Question must specify one supported scenario")
        try:
            arguments = json.loads(calls[0].function.arguments)
        except json.JSONDecodeError as error:
            raise ValueError("Language model returned invalid scenario arguments") from error
        return {"scenario": ScenarioIntent.model_validate(arguments).scenario}

    def simulate(state: WorkflowState) -> WorkflowState:
        return {"result": forecast(state["scenario"], history, model)}

    def explain(state: WorkflowState) -> WorkflowState:
        current = state["request"]
        result = state["result"]
        if current.mode == "deterministic":
            return {"conclusion": _deterministic_conclusion(result)}
        context = {
            "question": current.question,
            "recent_history": [message.model_dump() for message in current.history[-MAX_HISTORY_MESSAGES:]],
            "historical_baseline": {
                "revenue": result.baseline_revenue,
                "profit": result.baseline_profit,
                "margin_pct": result.baseline_margin_pct,
            },
            "latest_scenario": state["scenario"].model_dump(),
            "simulator_output": result.model_dump(),
        }
        response = cast(Completion, completion)(
            model=model_name,
            messages=[
                {"role": "system", "content": prompts["insight_generation"]},
                {"role": "user", "content": json.dumps(context)},
            ],
        )
        conclusion = response.choices[0].message.content
        if not isinstance(conclusion, str) or not conclusion.strip():
            raise RuntimeError("Language provider returned no insight")
        return {"conclusion": conclusion.strip()}

    graph = StateGraph(WorkflowState)
    graph.add_node("extract", extract)
    graph.add_node("simulate", simulate)
    graph.add_node("explain", explain)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "simulate")
    graph.add_edge("simulate", "explain")
    graph.add_edge("explain", END)
    state = cast(WorkflowState, graph.compile().invoke({"request": request}))
    return WorkflowResponse(
        mode=request.mode, scenario=state["scenario"], result=state["result"], conclusion=state["conclusion"]
    )
