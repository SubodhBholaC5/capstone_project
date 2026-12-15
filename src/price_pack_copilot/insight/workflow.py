"""LangGraph tool workflow with simulator-owned calculations."""

import json
from typing import Any, TypedDict, cast

import pandas as pd
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from sklearn.pipeline import Pipeline

from price_pack_copilot.simulator.forecast import ForecastRequest, forecast


class InsightState(TypedDict, total=False):
    question: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    explanation: str


def answer_with_workflow(
    question: str, history: pd.DataFrame, model: Pipeline, client: OpenAI, model_name: str
) -> InsightState:
    """Interpret a question, invoke the simulator, then explain its results."""
    tool = {
        "type": "function",
        "name": "simulate_price_volume",
        "description": "Forecast monthly units, revenue, profit and margin for one historical product.",
        "parameters": ForecastRequest.model_json_schema(),
    }

    def interpret(state: InsightState) -> InsightState:
        response = client.responses.create(
            model=model_name,
            input=state["question"],
            tools=cast(Any, [tool]),
            tool_choice=cast(Any, {"type": "function", "name": "simulate_price_volume"}),
            store=False,
        )
        calls = [
            item for item in response.output if item.type == "function_call" and item.name == "simulate_price_volume"
        ]
        if len(calls) != 1:
            raise ValueError("Question must specify one supported scenario")
        return {"arguments": json.loads(calls[0].arguments)}

    def simulate(state: InsightState) -> InsightState:
        request = ForecastRequest.model_validate(state["arguments"])
        return {"result": forecast(request, history, model).model_dump()}

    def explain(state: InsightState) -> InsightState:
        response = client.responses.create(
            model=model_name,
            store=False,
            instructions="Explain only the supplied simulator results. Do not recalculate. State assumptions and limitations.",
            input=json.dumps({"question": state["question"], "simulator_result": state["result"]}),
        )
        if not response.output_text:
            raise RuntimeError("Language provider returned no explanation")
        return {"explanation": response.output_text}

    graph = StateGraph(InsightState)
    graph.add_node("interpret", interpret)
    graph.add_node("simulate", simulate)
    graph.add_node("explain", explain)
    graph.add_edge(START, "interpret")
    graph.add_edge("interpret", "simulate")
    graph.add_edge("simulate", "explain")
    graph.add_edge("explain", END)
    return cast(InsightState, graph.compile().invoke({"question": question}))
