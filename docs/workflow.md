# Session workflow

`POST /workflow` enters a LangGraph graph with `extract → simulate → explain` nodes.

- Deterministic requests provide a `ForecastRequest` directly. The graph validates it, invokes the trained simulator and produces a concise Python conclusion without an LLM.
- Natural language requests use LiteLLM function calling to produce a Pydantic `ScenarioIntent`. Missing or unsupported scenarios are rejected. The simulator alone calculates volume and financial outcomes. The insight node receives the latest scenario, historical baseline, full simulator result and up to five recent messages. It returns a validated `WorkflowResponse`.
- Prompts for extraction and insight generation are versioned in `configs/base.yml`. `PPA_PROMPT_PATH` can point to another prompt file.
- Streamlit holds the recent five messages in `st.session_state` and sends them with each follow-up. The API is stateless; a new browser session starts fresh.

Set `PPA_LLM_MODEL=anthropic/<model-name>` and `ANTHROPIC_API_KEY` for an Anthropic API model, or use another LiteLLM provider prefix and its respective environment credential. Deterministic requests need no API key. The project does not store provider credentials in prompts, request bodies or session history.
