# Regression forecast and insight workflow

## Source layout

- `ui/`: FastAPI and Streamlit. Root `api.py` and `frontend.py` remain compatibility entry points.
- `simulator/`: CSV validation, scikit-learn linear regression and bounded financial forecasts.
- `insight/`: LangGraph interpretation → simulator function → explanation using the OpenAI Python SDK.
- `integration/`: loads history and trains the model once during API startup.
- `services/`: original elasticity comparison and copilot endpoints remain available for existing clients.

## Dataset and behavior

`data/raw/price_volume_history.csv` contains **synthetic illustrative** monthly observations. The five model inputs are product ID, price, size in ml, package type, and demand index. The label is units sold. Unit cost and fixed monthly expenses support the financial calculations; they are not model features.

The API fits the regression at startup. `GET /forecast/products` exposes supported products and observed ranges. `POST /forecast` returns predicted or user assumed volume, revenue, simulated profit, margin and baseline changes. Unsupported product, size, package, price or demand is rejected with HTTP 422. `POST /insights` takes a natural language question and uses LangGraph to invoke the same forecast function before requesting an explanation. It requires `OPENAI_API_KEY` and `OPENAI_MODEL`.

Baseline uses the middle observed product price and the nearest observed demand index. Costs are fixed per product. Taxes and inventory constraints are excluded. These synthetic observations are not a validated causal price response model.

## Run

Use `uv sync`, then start the API with `uv run python -m price_pack_copilot.main` and Streamlit with `uv run streamlit run src/price_pack_copilot/frontend.py`.

## What changed

No source notebook cells were converted. The previous fixed elasticity simulator remains in `services/simulator.py`; the new labelled CSV is loaded by `simulator/regression.py`, trained in `integration/runtime.py`, and used for inference in `simulator/forecast.py`. The new AI workflow is `insight/workflow.py`.
