# ML simulator: data, evaluation, persistence, and serving

## Purpose and scope

The regression simulator estimates monthly `units_sold` for one supported fixed pack from product ID, price, and demand index. Python then calculates revenue, cost, profit, margin, and comparisons with a historical baseline. It does not optimize pack sizes or estimate causal price elasticity. The original catalog-based elasticity simulator remains available for the legacy comparison routes.

## Dataset and data quality

The regression dataset is `datasets/price_volume_history_5000.xlsx`, sheet `in`, with 5,000 rows and eight columns: `product_id`, `price`, `size_ml`, `package_type`, `demand_index`, `units_sold`, `unit_cost`, and `fixed_monthly_expenses`. It has 2,500 rows per product, no missing values, and four exact duplicate rows. The Phase 3 loader preserves duplicates because there is no row/time identifier to determine whether they represent valid repeated observations. It groups identical model predictors together during splitting.

Price ranges are 8.50–11.00 for `demo_330ml_6pk` and 10.80–13.20 for `demo_500ml_4pk`; demand index ranges 0.90–1.10 for both. Size, package type, unit cost and fixed monthly expenses are constant within each product. The product attributes are tied: 330 ml always maps to `can_6`, and 500 ml always maps to `bottle_4`.

The source workbook has synthetic/illustrative characteristics. Its correlations and model metrics do not establish causal response or real-world forecast accuracy.

## Preparation, roles, and duplicate handling

`simulator/regression.py::load_history` reads CSV for legacy callers and Excel sheet `in` for the new workflow. The serving runtime defaults to the workbook, and artifact checksum validation ensures the loaded workbook matches training provenance. The loader checks required columns, missing and non-finite values, numeric conversion, positive price/size/demand, nonnegative units and costs, whole-number size, and product-level consistency of size, package and financial inputs.

Feature roles:

| Role | Columns |
|---|---|
| Demand features | `product_id`, `price`, `demand_index` |
| Target | `units_sold` (unscaled packs) |
| Product metadata | `size_ml`, `package_type` |
| Financial inputs | `unit_cost`, `fixed_monthly_expenses` |

Size and package are excluded from the demand model because each is fixed for a product and therefore redundant with `product_id` in this dataset. Costs are applied after prediction and are not demand drivers in this model.

Exact duplicate rows remain in the data. No deduplication is performed because their provenance is unknown. During the approximate 80/20 grouped split, and during grouped CV, identical predictor tuples (`product_id`, `price`, `demand_index`) cannot appear across partitions/folds.

## Preprocessing and model evaluation

`simulator/evaluation.py::build_common_model` builds a scikit-learn pipeline. It one-hot encodes `product_id` (with one reference category dropped to avoid redundant intercept columns) and applies `StandardScaler` independently to price and demand index. In shared models the scaler is fitted on both products' training rows. In separate-product candidates, the scaler is fitted within each product. Since preprocessing is inside each pipeline, every CV fold fits it only on that fold's training rows. The target remains in original pack units.

The Phase 4 split used 4,020 training records and 980 untouched test records. Five-fold `GroupKFold` on the 4,020 training rows compared a per-product mean baseline and three linear regressions: common, common with product-specific price/demand interactions, and separate product models. Selection used equal-weight average product MAE.

### Phase 4 cross-validation results

Metrics below use out-of-fold predictions on the 4,020 training records; MAE/RMSE are packs sold.

| Candidate | Overall MAE | Overall RMSE | Overall R² | 330 ml MAE | 500 ml MAE |
|---|---:|---:|---:|---:|---:|
| Common Linear Regression | 47.244 | 59.518 | 0.999 | 46.082 | 48.396 |
| Common with product interactions | 47.259 | 59.539 | 0.999 | 46.086 | 48.421 |
| Separate product models | 47.259 | 59.539 | 0.999 | 46.086 | 48.421 |
| Product mean baseline | 838.947 | 1,028.542 | 0.718 | 852.595 | 825.421 |

Common Linear Regression was selected. Its product-macro MAE was 47.239 packs versus 47.254 for the interaction and separate models. The difference is small; the common model was chosen for simplicity and maintainability.

### Phase 4 held-out test results

These metrics belong to the candidate trained on 4,020 records, evaluated once on the 980 held-out records. They do **not** measure the final model retrained on all 5,000 records.

| Segment | Rows | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Overall | 980 | 48.003 | 60.295 | 0.9990 |
| `demo_330ml_6pk` | 499 | 50.200 | 62.428 | 0.9967 |
| `demo_500ml_4pk` | 481 | 45.724 | 57.998 | 0.9968 |

Held-out MAPE was 0.578% for the 4,020-row fit. These statistics are dataset-specific and do not establish real-world generalization.

## Final training and persistence

Phase 5 trained the selected common pipeline on all 5,000 validated records. No independent holdout remains for this final fit; training-set scores are not represented as test metrics. The artifact is `models/price_volume_common_linear.joblib` and includes the fitted encoder, scaler and regression model plus metadata: format/model version, workbook name and SHA-256 (`ff7bd684c189734aa9c9cd8d6551fe4c9e5cb316b91da7cc0e37bf022ec535a6`), 5,000 training rows, feature/target names, supported product ranges and Python/pandas/NumPy/scikit-learn/joblib versions.

From the repository root, reproduce final training with:

```bash
uv run --frozen python -m price_pack_copilot.simulator.model_artifact
```

The script accepts `PPA_HISTORY_PATH` and `PPA_MODEL_ARTIFACT_PATH`; defaults are the new workbook and artifact paths. Trusted local loading is:

```python
from pathlib import Path
from price_pack_copilot.simulator.model_artifact import load_model_artifact

model, metadata = load_model_artifact(Path("models/price_volume_common_linear.joblib"))
```

Joblib uses pickle serialization. Loading an untrusted artifact can execute arbitrary code; only load a trusted locally generated artifact.

## Runtime inference, validation, and accounting

At API app creation, `integration/runtime.py::load_runtime` loads the validated workbook and artifact once. It checks artifact checksum, row count, feature names and product IDs; a missing, invalid or mismatched artifact fails startup. It does not fit or fall back to the previous CSV regression model. The prediction pipeline receives only product ID, price and demand index; stored encoder/scaler are reused. `simulator/forecast.py::forecast(request, history, model)` retains its three-argument contract.

The request also carries `size_ml` and `package_type` for product validation. Price and demand index must be finite, positive, and within their per-product observed ranges. Unknown products or mismatched metadata are rejected. Non-finite or nonpositive model estimates are refused. A supplied positive `assumed_units` controls financial calculations and is marked `user assumption`; the model estimate remains separately reported.

Range validation checks price and demand independently. It does not guarantee that the pair was jointly observed or well supported; sparse combinations can still pass. Do not treat these bounds as a statistical confidence region.

For the selected product, `unit_cost` and `fixed_monthly_expenses` come from validated workbook rows and are constant per product:

- `revenue = price × units`
- `variable cost = unit_cost × units`
- `total cost = variable cost + fixed_monthly_expenses`
- `simulated profit = revenue − total cost`
- `margin_pct = 100 × simulated profit / revenue`

Baseline policy is unchanged: choose the middle distinct observed product price, then the historical row at that price with the demand index nearest the request. Baseline revenue/profit/margin use that row's observed units and the same product-specific costs. This is a mechanical comparator, not necessarily a business-approved or causal counterfactual. Taxes, inventory, promotions and variable costs are excluded.

## Contracts and verification

`POST /forecast` keeps the existing ForecastRequest/ForecastResult contracts. The API calls the same forecast function; `insight/workflow.py` also calls that function and explains the result. No UI or insight business logic is needed for model preprocessing. The older catalog elasticity routes continue to use `configs/catalog.json` and `services/simulator.py` independently.

Phase 7 focused simulator/ML verification recorded 34 passing tests; a later typing cleanup reran 27 focused tests successfully and mypy passed. The repository has also had isort import-order issues and a Black check timeout in prior verification; clean current full-suite results should be confirmed in the active checkout before release. Automated API TestClient startup has stalled in fixture setup. In the Codex environment the backend started but could not bind localhost, preventing HTTP verification there.

For local manual API verification, start the backend in one terminal:

```bash
uv run --frozen python -m price_pack_copilot.main
```

Then run in another terminal:

```bash
curl --fail-with-body --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"product_id":"demo_500ml_4pk","price":12.0,"size_ml":500,"package_type":"bottle_4","demand_index":1.0}' \
  http://127.0.0.1:8000/forecast
```

For the reviewed artifact/input, direct pipeline, runtime, forecast function and manually observed response agreed at 7,000.184669981712 estimated units, revenue 84,002.21603978056, and simulated profit 20,000.923349908568.

## Assumptions, limitations, and open issues

- The dataset is synthetic/illustrative; high test metrics are not evidence of real-world accuracy or causal price response.
- There is no time or row identifier, so temporal drift, seasonality and duplicate provenance cannot be assessed.
- The final all-row artifact has no independent holdout evaluation. Phase 4 results apply only to the earlier 4,020-row fit.
- Product, pack size and package are confounded; this dataset cannot identify their separate effects or support new products.
- The linear model assumes additive effects shared across products; model selection considered interactions but does not cover every possible model form.
- UI product switching is known to retain the prior product's price range; this is an unresolved frontend issue.
- API TestClient startup stalls, and local HTTP access is restricted in the Codex environment; manual local verification is provided above.
- Startup verifies dataset checksum and metadata consistency but joblib artifacts remain executable serialized data. Artifact provenance must be trusted.

## Architecture

```mermaid
flowchart LR
  subgraph Offline[Offline training]
    X[Workbook sheet in] --> V[Validate and group split]
    V --> CV[Grouped CV and model selection]
    X --> F[Fit selected pipeline on all 5000 rows]
    F --> J[Joblib pipeline plus metadata]
  end
  subgraph Runtime[API inference]
    J --> L[Startup artifact and checksum validation]
    X --> L
    U[UI forecast request] --> A[FastAPI forecast route]
    A --> S[Validate product, pack, price and demand]
    L --> S
    S --> P[Pipeline prediction]
    P --> C[Financials and historical baseline]
    C --> R[Forecast response]
    I[Insight workflow] --> S
  end
```
