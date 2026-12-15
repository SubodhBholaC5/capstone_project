# Price Pack Architecture Copilot

Streamlit UI backed by FastAPI. The regression forecast trains a scikit-learn linear model on labelled **synthetic monthly history** and estimates packs sold from five inputs: product, price, size, package, and demand index. Python calculates revenue, simulated profit, and margin. An optional LangGraph workflow uses LiteLLM to interpret a question, call the simulator, and explain its output.

## Run locally

From the repository root (`capstone_project`), install [uv](https://docs.astral.sh/uv/) and run these commands in PowerShell. The dedicated `.venv_app` environment avoids conflicts with an existing `.venv`:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv_app'
uv sync --frozen
```

Create `.env` only if it does not already exist. Keep your existing API key when updating configuration:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

For AI insights, set `PPA_LLM_MODEL` and the matching provider API key in `.env`, then restart FastAPI. For Claude through LiteLLM, use `PPA_LLM_MODEL=anthropic/<your-available-model>` and `ANTHROPIC_API_KEY`. Deterministic simulation works without a key.

Start FastAPI in the first terminal:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv_app'
uv run python -m price_pack_copilot.main
```

Start Streamlit in a second terminal, also from the repository root:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv_app'
uv run streamlit run src/price_pack_copilot/frontend.py
```

Open `http://localhost:8501`. The API is at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

## Try the regression forecast

In Streamlit, choose **Deterministic simulator** on the left. Select `demo_330ml_6pk`, enter a price of `10`, leave the demand index at `1.0`, and select **Run simulator**. A zero volume override uses the model estimate; a positive override uses your assumed volume for the financial calculations. The cards below show revenue, simulated profit, and margin against a historical baseline. The right-side **User Guide** groups key terms, assumptions and an example from [the UI guide](docs/simulator_ui_guide.md). Expand **How to read this simulator** below the panels for the model explanation.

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

`GET /forecast/products` lists supported products, pack attributes, and observed price and demand ranges. The forecast returns HTTP 422 for a product, pack, price, or demand outside those limits. With a configured LiteLLM provider, choose **Ask AI** on the left or call `POST /workflow` in NLP mode with a question such as `For demo_330ml_6pk, size 330 ml, can_6 package, price 10 and demand index 1.0, what happens to sales and profit?`.

`POST /workflow` accepts a validated scenario or a natural language question. The NLP route extracts intent and attributes with LiteLLM tool calling, then runs the same simulator and returns a fixed result and conclusion. Streamlit retains up to five prior chat messages. A Claude web subscription token may not be an Anthropic API key. The original `/scenarios/compare` and `/copilot` endpoints remain available for API clients.

## Configuration and data

Settings load from `.env`; process environment variables take precedence. Paths are relative to the repository root.

| Variable | Purpose |
| --- | --- |
| `PPA_HISTORY_PATH` | Labelled CSV; defaults to `data/raw/price_volume_history_5000.csv` |
| `PPA_CATALOG_PATH` | Original JSON calibration; defaults to `configs/catalog.json` |
| `PPA_API_URL` | FastAPI URL used by Streamlit |
| `PPA_REQUEST_TIMEOUT_SECONDS` | UI request timeout |
| `PPA_SIMULATION_BUDGET_MS` | Original simulator compute budget |
| `PPA_LOG_LEVEL` | Logging level |
| `PPA_LLM_MODEL` | LiteLLM model with provider prefix, such as `anthropic/<model>` |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | Matching provider API key; deterministic mode needs no key |
| `PPA_PROMPT_PATH` | Workflow prompts; defaults to `configs/base.yml` |
| `PPA_LLM_TIMEOUT_SECONDS` | Timeout per LLM request |
| `OPENAI_RESPONSES_URL`, `PPA_MAX_OUTPUT_TOKENS` | Original copilot endpoint settings |

The tracked [5,000-row history](data/raw/price_volume_history_5000.csv) contains example labels (`units_sold`) plus unit cost and fixed monthly expenses. Recreate it with `uv run python -m price_pack_copilot.simulator.generate_history`. Cost fields support the financial formulas, not regression training. The baseline uses the middle observed price and nearest observed demand index for each product. Revenue is price times units; simulated profit is revenue minus unit cost times units and fixed monthly expenses; margin is profit divided by revenue. Taxes and inventory constraints are excluded. These synthetic observations are illustrative, not a validated causal demand forecast.

## Source layout

```text
src/price_pack_copilot/
  ui/             FastAPI routes and Streamlit interface
  simulator/      History validation, regression training, bounded forecast
  insight/        LangGraph tool workflow and OpenAI explanation
  integration/    Startup loading and model fitting
  services/       Original elasticity comparison and copilot
  api.py          Compatibility import for the API entry point
  frontend.py     Compatibility Streamlit entry point
  config.py       Environment settings
  main.py         API launcher
data/raw/price_volume_history_5000.csv
tests/test_regression.py
```

See [workflow notes](docs/regression_workflow.md) for the new data flow.

## Run checks

```powershell
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy
uv run pytest
```

The automated tests do not require an API key or running server.
