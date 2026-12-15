# LLM call and simulator flow

![Price Pack Architecture Copilot workflow](workflow.svg)

```mermaid
flowchart TD
    UI[Streamlit] --> API[FastAPI]
    API --> D{Request type}
    D -->|Single price| W[LangGraph workflow]
    D -->|Two prices| C[Catalog elasticity comparison]
    D -->|Planner question via Responses API| R[Responses API interpretation]
    W --> F[Regression forecast]
    R --> V[Validate function arguments]
    V --> C
    C --> T[Authoritative comparison results]
    T --> R2[Responses API explanation]
    R2 --> API
    F --> API
    T --> API
    API --> UI
```

## Responses API call sequence

`POST /copilot` receives a planner question. `services/copilot.py` sends the question, catalog, and strict `compare_scenarios` function schema to the Responses API. The model returns one function call containing candidate product IDs and prices. Python validates the arguments with `ComparisonRequest`, calculates every candidate and baseline with `compare_scenarios`, and includes refusals, assumptions, and timing in the tool result. A second Responses API call receives the original question, the model's function call, and the function output under the matching `call_id`. Tools are disabled in this second call. Its text is returned as an explanation alongside the authoritative Python comparison.

The model cannot supply elasticity, costs, baseline units, or price bounds. Unknown products and invalid arguments are rejected. A scenario outside calibrated bounds gets a refusal without projected values. The explanation is model generated and should be checked against the returned numbers.

The current Streamlit **Ask AI** mode uses a separate LiteLLM LangGraph path: one model call extracts a single `ForecastRequest`, Python runs the regression forecast, and another model call explains the fixed result. It requires `PPA_LLM_MODEL` and the matching provider key. The Responses API comparison path requires `OPENAI_API_KEY` and `OPENAI_MODEL` and is available through `POST /copilot`. These paths use different simulators and cost definitions; their results should not be combined as one comparison.

## Testing without a key

`tests/test_copilot.py` mocks both Responses API replies and checks the function call, validated simulator result, and second request's tool output. `tests/test_workflow.py` mocks LiteLLM extraction and explanation. These tests exercise the application flow without contacting a provider. A live call is still needed to verify the selected model, account access, and network certificates. No API key is needed for deterministic routes.

## Remaining validation

Use a labelled planner question set to measure tool argument accuracy and refusals. Benchmark p50 and p95 response times with representative scenarios. Review model explanations for numerical fidelity and test a live account before deployment. The historical dataset is synthetic; commercial elasticity accuracy remains unvalidated.
