"""Streamlit interface for deterministic and natural language scenarios."""

import base64
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from price_pack_copilot.config import load_settings

GUIDE_PATH = Path(__file__).resolve().parents[3] / "docs" / "simulator_ui_guide.md"
BACKGROUND_PATH = Path(__file__).resolve().parent / "assets" / "dashboard_background.png"


@st.cache_data
def _background_image() -> str:
    return base64.b64encode(BACKGROUND_PATH.read_bytes()).decode("ascii")


def _page_style() -> None:
    st.markdown(
        f"""<style>
        .stApp {{ background: linear-gradient(rgba(4, 24, 45, .25), rgba(4, 24, 45, .25)),
            url('data:image/png;base64,{_background_image()}') center center / cover fixed; }}
        .block-container {{ max-width: 100%; min-height: 100vh; padding: 1.5rem 2.5rem 3rem; }}
        .block-container h1 {{ color: white; }}
        [data-testid="stVerticalBlockBorderWrapper"] {{ background: rgba(5, 30, 52, .88);
            border-radius: 14px; padding: .25rem; }}
        .st-key-input_mode [role="radiogroup"] {{ justify-content: center; }}
        </style>""",
        unsafe_allow_html=True,
    )


def _guide_section(guide: str, heading: str) -> str:
    marker = f"## {heading}\n"
    if marker not in guide:
        raise ValueError(f"Guide section missing: {heading}")
    return guide.split(marker, 1)[1].split("\n## ", 1)[0].strip()


def _request(method: str, path: str, api_url: str, timeout: float, payload: dict[str, Any] | None = None) -> Any:
    with httpx.Client(base_url=api_url, timeout=timeout) as client:
        response = client.request(method, path, json=payload)
        response.raise_for_status()
        return response.json()


def _error_message(error: httpx.HTTPError | ValueError) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        detail = error.response.json().get("detail", error.response.text)
        return f"Request refused ({error.response.status_code}): {detail}"
    if isinstance(error, httpx.HTTPError):
        return "API request failed. Check that the server is available and retry."
    return str(error)


def _display_result(result: dict[str, Any], currency: str) -> None:
    st.subheader("Scenario results")
    st.caption(
        f"{result['product_id']} · {result['volume_source'].title()}: {result['units']:,.0f} packs "
        f"(model estimate: {result['model_estimated_units']:,.0f})"
    )
    revenue, profit, margin = st.columns(3)
    revenue.metric("Revenue", f"{currency} {result['revenue']:,.2f}", f"{result['revenue_change_pct']:+.2f}%")
    profit.metric(
        "Simulated profit",
        f"{currency} {result['simulated_profit']:,.2f}",
        f"{currency} {result['profit_change']:+,.2f}",
    )
    margin.metric("Margin", f"{result['margin_pct']:.2f}%", f"{result['margin_change_pp']:+.2f} pp")
    with st.expander("Baseline and calculation details"):
        st.write(f"Baseline revenue: {currency} {result['baseline_revenue']:,.2f}")
        st.write(f"Baseline profit: {currency} {result['baseline_profit']:,.2f}")
        st.write(f"Baseline margin: {result['baseline_margin_pct']:.2f}%")
        st.write(f"Scenario total cost: {currency} {result['total_cost']:,.2f}")
        for assumption in result["assumptions"]:
            st.caption(assumption)


def _remember(user_text: str, conclusion: str) -> None:
    history = st.session_state.get("workflow_history", [])
    history.extend([{"role": "user", "content": user_text}, {"role": "assistant", "content": conclusion}])
    st.session_state["workflow_history"] = history[-5:]


def main() -> None:
    """Render two input modes, reference content and simulator results."""
    st.set_page_config(page_title="Price and Volume Simulator", layout="wide")
    _page_style()
    settings = load_settings()
    st.title("Price and Volume Simulator")
    st.markdown(
        "<p style='color:white'>Explore one monthly price scenario using synthetic historical data.</p>",
        unsafe_allow_html=True,
    )
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    try:
        catalog = _request("GET", "/catalog", settings["api_url"], settings["request_timeout"])
        product_rows = _request("GET", "/forecast/products", settings["api_url"], settings["request_timeout"])
        if not isinstance(product_rows, list):
            raise ValueError("Product metadata is unavailable")
    except (httpx.HTTPError, ValueError) as error:
        st.error(f"Cannot load calibration. {_error_message(error)}")
        return
    products = {row["product_id"]: row for row in product_rows}
    names = {row["product_id"]: row["name"] for row in catalog["products"]}
    left, right = st.columns([1.65, 1], gap="medium", vertical_alignment="top")
    with left:
        with st.container(height=650, border=True):
            st.markdown("<h3 style='text-align:center'>Explore a scenario</h3>", unsafe_allow_html=True)
            mode = st.radio(
                "Choose how to explore",
                ["Deterministic simulator", "Ask AI"],
                horizontal=True,
                label_visibility="collapsed",
                key="input_mode",
            )
            if mode == "Deterministic simulator":
                with st.form("simulator_form"):
                    product_id = st.selectbox(
                        "Product",
                        list(products),
                        format_func=lambda value: names.get(value, value),
                        help="The historical product whose monthly sales you want to estimate.",
                    )
                    selected = products[product_id]
                    st.caption(f"Pack: {selected['size_ml']} ml · {selected['package_type']}")
                    price_column, demand_column = st.columns(2, gap="medium")
                    with price_column:
                        price = st.number_input(
                            "New price per pack",
                            min_value=float(selected["min_price"]),
                            max_value=float(selected["max_price"]),
                            value=float(selected["min_price"]),
                            help="Selling price to test, within the observed range.",
                        )
                    with demand_column:
                        demand = st.number_input(
                            "Demand index",
                            min_value=float(selected["min_demand"]),
                            max_value=float(selected["max_demand"]),
                            value=1.0,
                            help="1.0 is typical demand; above 1.0 is stronger, below is weaker.",
                        )
                    st.caption(
                        "Price is the proposed selling price. Demand index represents monthly market conditions (1.0 = typical)."
                    )
                    assumed = st.number_input(
                        "Monthly volume override",
                        min_value=0.0,
                        value=0.0,
                        help="Leave at 0 for the model estimate; enter a positive number for your own assumption.",
                    )
                    st.caption("Leave volume at 0 to use the model estimate.")
                    submitted = st.form_submit_button("Run simulator", use_container_width=True)
                if submitted:
                    payload = {
                        "product_id": product_id,
                        "price": price,
                        "size_ml": selected["size_ml"],
                        "package_type": selected["package_type"],
                        "demand_index": demand,
                        "assumed_units": assumed or None,
                    }
                    try:
                        outcome = _request(
                            "POST",
                            "/workflow",
                            settings["api_url"],
                            settings["request_timeout"],
                            {
                                "mode": "deterministic",
                                "scenario": payload,
                                "history": st.session_state.get("workflow_history", []),
                            },
                        )
                        st.session_state["simulator_result"] = outcome
                        _remember(
                            f"Simulate {product_id} at price {price:g} and demand {demand:g}", outcome["conclusion"]
                        )
                        st.session_state.pop("ai_result", None)
                    except (httpx.HTTPError, ValueError) as error:
                        st.session_state.pop("simulator_result", None)
                        st.error(_error_message(error))
            else:
                st.caption("Ask about one supported product, price and demand level. AI requires a provider API key.")
                for message in st.session_state.get("workflow_history", []):
                    with st.chat_message(message["role"]):
                        st.write(message["content"])
                question = st.text_area(
                    "Your question",
                    placeholder="For demo_330ml_6pk at price 10 and demand index 1.0, what happens to profit?",
                    help="Include a product, pack, new price and demand index. AI calls the simulator for numbers.",
                )
                if st.button("Generate insight", disabled=not question.strip(), use_container_width=True):
                    try:
                        outcome = _request(
                            "POST",
                            "/workflow",
                            settings["api_url"],
                            2 * settings["llm_timeout"],
                            {
                                "mode": "nlp",
                                "question": question,
                                "history": st.session_state.get("workflow_history", []),
                            },
                        )
                        st.session_state["ai_result"] = outcome
                        _remember(question, outcome["conclusion"])
                        st.session_state.pop("simulator_result", None)
                    except (httpx.HTTPError, ValueError) as error:
                        st.session_state.pop("ai_result", None)
                        st.error(_error_message(error))
    with right:
        with st.container(height=650, border=True):
            st.subheader("User Guide")
            with st.container(border=True):
                st.markdown("#### Key terminologies")
                st.markdown(_guide_section(guide, "Key terminologies"))
            with st.container(border=True):
                st.markdown("#### Assumptions")
                st.markdown(_guide_section(guide, "Assumptions"))
            with st.container(border=True):
                st.markdown("#### Example")
                st.markdown(_guide_section(guide, "Example"))
    if mode == "Deterministic simulator" and "simulator_result" in st.session_state:
        outcome = st.session_state["simulator_result"]
        _display_result(outcome["result"], catalog["currency"])
        st.info(outcome["conclusion"])
    if mode == "Ask AI" and "ai_result" in st.session_state:
        insight = st.session_state["ai_result"]
        _display_result(insight["result"], catalog["currency"])
        st.subheader("AI explanation")
        st.write(insight["conclusion"])
    with st.container(border=True):
        with st.expander("How to read this simulator"):
            st.markdown(_guide_section(guide, "Model explanation"))
            st.download_button(
                "Download the full guide", guide, file_name="simulator_ui_guide.md", mime="text/markdown"
            )


if __name__ == "__main__":
    main()
