"""FastAPI application factory and serving boundary."""

import logging
import os
from functools import partial

import httpx
from fastapi import FastAPI, HTTPException
from openai import OpenAIError

from price_pack_copilot.config import load_settings
from price_pack_copilot.insight.workflow import WorkflowRequest, WorkflowResponse, load_prompts, run_workflow
from price_pack_copilot.models import Catalog, Comparison, ComparisonRequest, CopilotRequest, CopilotResponse
from price_pack_copilot.services.catalog import load_catalog
from price_pack_copilot.services.copilot import answer_question
from price_pack_copilot.services.simulator import compare_scenarios
from price_pack_copilot.simulator.forecast import ForecastRequest, ForecastResult, baseline_price_for_product, forecast
from price_pack_copilot.simulator.regression import load_history, train_volume_model

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create the API, failing startup immediately for invalid local configuration.

    Returns:
        API with validated calibration loaded once per worker.

    Raises:
        OSError: If the catalog is unavailable.
        ValueError: If settings or calibration are invalid.
    """
    settings = load_settings()
    catalog = load_catalog(settings["catalog_path"])
    history = load_history(settings["history_path"])
    volume_model = train_volume_model(history)
    prompts = load_prompts(settings["prompt_path"])
    app = FastAPI(title="Price Pack Architecture Copilot", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report readiness after configuration and calibration validation."""
        return {"status": "ok", "dataset_id": catalog.dataset_id}

    @app.get("/catalog", response_model=Catalog)
    def get_catalog() -> Catalog:
        """Expose supported packs and their explicit assumptions."""
        return catalog

    @app.post("/forecast", response_model=ForecastResult)
    def forecast_scenario(request: ForecastRequest) -> ForecastResult:
        """Calculate a bounded monthly scenario from trained regression."""
        try:
            return forecast(request, history, volume_model)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/forecast/products")
    def forecast_products() -> list[dict[str, object]]:
        """Expose historical product attributes and observed input bounds."""
        products: list[dict[str, object]] = []
        for product_id, rows in history.groupby("product_id"):
            baseline_price = baseline_price_for_product(rows)
            candidates = rows.loc[rows["price"] == baseline_price]
            baseline = candidates.loc[(candidates["demand_index"] - 1.0).abs().idxmin()]
            baseline_units = float(baseline["units_sold"])
            baseline_revenue = baseline_price * baseline_units
            baseline_profit = (baseline_price - float(baseline["unit_cost"])) * baseline_units - float(
                baseline["fixed_monthly_expenses"]
            )
            products.append(
                {
                    "product_id": str(product_id),
                    "size_ml": int(rows["size_ml"].iloc[0]),
                    "package_type": str(rows["package_type"].iloc[0]),
                    "min_price": float(rows["price"].min()),
                    "max_price": float(rows["price"].max()),
                    "min_demand": float(rows["demand_index"].min()),
                    "max_demand": float(rows["demand_index"].max()),
                    "baseline_price": baseline_price,
                    "baseline_units": baseline_units,
                    "baseline_revenue": baseline_revenue,
                    "baseline_profit": baseline_profit,
                    "baseline_margin_pct": 100 * baseline_profit / baseline_revenue,
                }
            )
        return products

    @app.post("/workflow", response_model=WorkflowResponse)
    def execute_workflow(request: WorkflowRequest) -> WorkflowResponse:
        """Run a deterministic or LiteLLM scenario workflow."""
        provider = settings["llm_model"].split("/", 1)[0]
        key_name = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider)
        if request.mode == "nlp" and (not settings["llm_model"] or (key_name and not os.getenv(key_name))):
            raise HTTPException(status_code=503, detail="Configure PPA_LLM_MODEL and its provider API key")
        try:
            if request.mode == "nlp":
                from litellm import completion as provider_completion

                return run_workflow(
                    request,
                    history,
                    volume_model,
                    prompts,
                    settings["llm_model"],
                    partial(provider_completion, timeout=settings["llm_timeout"]),
                )
            return run_workflow(request, history, volume_model, prompts)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except (OpenAIError, RuntimeError) as error:
            logger.warning("Workflow provider failed: %s", type(error).__name__)
            raise HTTPException(status_code=502, detail="Language provider failed") from error

    @app.post("/insights", response_model=WorkflowResponse)
    def generate_insight(request: CopilotRequest) -> WorkflowResponse:
        """Accept one natural language turn through the compatibility route."""
        return execute_workflow(WorkflowRequest(mode="nlp", question=request.question))

    @app.post("/scenarios/compare", response_model=Comparison)
    def compare(request: ComparisonRequest) -> Comparison:
        """Compare candidate prices, retaining losses and explicit refusals."""
        try:
            return compare_scenarios(request, catalog, settings["simulation_budget_ms"])
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/copilot", response_model=CopilotResponse)
    def copilot(request: CopilotRequest) -> CopilotResponse:
        """Interpret a planner question through the optional Responses integration."""
        if not settings["openai_api_key"] or not settings["openai_model"]:
            raise HTTPException(
                status_code=503, detail="Natural-language mode requires server-side OpenAI configuration"
            )
        try:
            return answer_question(request.question, catalog, settings)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except httpx.TimeoutException as error:
            raise HTTPException(status_code=504, detail="Language provider timed out") from error
        except (httpx.HTTPError, RuntimeError, KeyError, TypeError) as error:
            logger.warning("Language provider failed: %s", type(error).__name__)
            raise HTTPException(
                status_code=502, detail="Language provider failed; use the manual comparison"
            ) from error

    return app
