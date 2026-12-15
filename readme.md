# Price Pack Architecture Copilot

Streamlit UI backed by FastAPI. Regression forecast loads a persisted scikit-learn pipeline trained on `datasets/price_volume_history_5000.xlsx`. It estimates packs sold from product, price, and demand index; Python calculates revenue, simulated profit, and margin. The included dataset is illustrative and does not establish real-world forecast accuracy. See [ML simulator documentation](docs/ml_simulator.md) for data checks, evaluation evidence, artifact metadata, assumptions, and limitations. An optional LangGraph workflow uses the OpenAI Python SDK to interpret a question, call the simulator, and explain its output.

## Run locally

From the repository root (`capstone_project`), install [uv](https://docs.astral.sh/uv/) and run:

```powershell
uv sync --frozen
```

Create `.env` only if it does not already exist. Keep your existing API key when updating configuration:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

For AI insights, set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env` to a valid key and a model available to your account. The regression forecast works without either setting.

Start FastAPI in the first terminal:

```powershell
uv run python -m price_pack_copilot.main
```

Start Streamlit in a second terminal, also from the repository root:

```powershell
uv run streamlit run src/price_pack_copilot/frontend.py
```

Open `http://localhost:8501`. The API is at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

## Try the regression forecast

In Streamlit, open **Regression forecast**. Select `demo_330ml_6pk`, enter a price of `10`, leave the demand index at `1.0`, and select **Forecast**. A zero volume override uses the model estimate; a positive override uses your assumed volume for the financial calculations. The cards show revenue, simulated profit, and margin against a historical baseline.

The API accepts the same five inputs. In PowerShell:

```powershell
$body = @{
    product_id = 'demo_330ml_6pk'
    price = 10
    size_ml = 330
    package_type = 'can_6'
    demand_index = 1.0
} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/forecast' -Method Post -ContentType 'application/json' -Body $body
```

`GET /forecast/products` lists supported products, pack attributes, and observed price and demand ranges. The forecast returns HTTP 422 for a product, pack, price, or demand outside those limits. With valid OpenAI configuration, use **Generate insight** or `POST /insights` with a question such as `For demo_330ml_6pk, size 330 ml, can_6 package, price 10 and demand index 1.0, what happens to sales and profit?`.

The original **Compare prices** and **Ask the copilot** tabs and their `/scenarios/compare` and `/copilot` endpoints remain available. They use the earlier fixed elasticity calculation.

## Configuration and data

Settings load from `.env`; process environment variables take precedence. Paths are relative to the repository root.

| Variable | Purpose |
| --- | --- |
| `PPA_HISTORY_PATH` | Validated regression workbook; defaults to `datasets/price_volume_history_5000.xlsx` |
| `PPA_MODEL_ARTIFACT_PATH` | Trusted fitted model; defaults to `models/price_volume_common_linear.joblib` |
| `PPA_CATALOG_PATH` | Original JSON calibration; defaults to `configs/catalog.json` |
| `PPA_API_URL` | FastAPI URL used by Streamlit |
| `PPA_REQUEST_TIMEOUT_SECONDS` | UI request timeout |
| `PPA_SIMULATION_BUDGET_MS` | Original simulator compute budget |
| `PPA_LOG_LEVEL` | Logging level |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Required for AI insights |
| `PPA_LLM_TIMEOUT_SECONDS` | Timeout per LLM request |
| `OPENAI_RESPONSES_URL`, `PPA_MAX_OUTPUT_TOKENS` | Original copilot endpoint settings |

The regression workbook contains `units_sold` labels and product financial inputs. Costs are used after prediction, not as demand model features. The baseline uses the middle distinct observed price and nearest observed demand index. Revenue is price times units; simulated profit is revenue minus variable costs and fixed monthly expenses; margin is profit divided by revenue. Taxes and inventory constraints are excluded. The original catalog-based elasticity simulator remains available for comparison routes.

## Source layout

```text
src/price_pack_copilot/
  ui/             FastAPI routes and Streamlit interface
  simulator/      History validation, regression training, bounded forecast
  insight/        LangGraph tool workflow and OpenAI explanation
  integration/    Startup loading and artifact validation
  services/       Original elasticity comparison and copilot
  api.py          Compatibility import for the API entry point
  frontend.py     Compatibility Streamlit entry point
  config.py       Environment settings
  main.py         API launcher
datasets/price_volume_history_5000.xlsx
models/price_volume_common_linear.joblib
tests/test_regression.py
```

See [ML simulator documentation](docs/ml_simulator.md) for the complete data, model, evaluation, persistence, and runtime workflow. The older [regression workflow notes](docs/regression_workflow.md) describe an earlier implementation and may not reflect the current artifact-backed runtime.

## Run checks

```powershell
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy
uv run pytest
```

The automated tests do not require an API key or running server.
