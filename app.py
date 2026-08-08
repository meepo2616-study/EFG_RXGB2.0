from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictor import SerraPredictor
from ui_components import (
    apply_page_style,
    card_header,
    comparison_figure,
    decomposition_figure,
    domain_row,
    status_badge,
)


st.set_page_config(
    page_title="EFG-RXGB Dam-Breach Estimator",
    page_icon="≋",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_page_style(ROOT / "assets" / "hohai_riverside_background.webp")


@st.cache_resource
def load_predictor() -> SerraPredictor:
    return SerraPredictor()


predictor = load_predictor()
metadata = predictor.metadata
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Dam-breach parameter estimation · EFG-RXGB v1.0</div>
      <h1>From empirical trend to residual-corrected prediction</h1>
      <p>Enter five routinely available dam and reservoir variables. The workspace evaluates applicability, decomposes the empirical and residual contributions, and compares three prediction strategies on one page.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

input_col, domain_col, qp_col, bave_col = st.columns([1.05, 1.05, 1.15, 1.15], gap="medium")

defaults = {feature: metadata["feature_quantiles"][feature]["median"] for feature in predictor.features}
labels = {
    "hd": "Dam height, hd (m)", "hw": "Water depth, hw (m)", "hb": "Breach height, hb (m)",
    "S": "Reservoir storage, S (m³)", "Vw": "Water volume, Vw (m³)",
}

with input_col:
    with st.container(border=True):
        card_header("01 · Input", "Single-case parameters", "Positive values are required; units follow the manuscript definitions.")
        values = {}
        for feature in predictor.features:
            values[feature] = st.number_input(
                labels[feature], min_value=1e-12, value=float(defaults[feature]), format="%.4g", key=f"input_{feature}"
            )
        st.markdown('<div class="tiny-note">Predictions refresh automatically when an input changes.</div>', unsafe_allow_html=True)

input_frame = pd.DataFrame([values])
domain = predictor.assess_domain(input_frame).iloc[0]
bundles = predictor.predict_one(values)

with domain_col:
    with st.container(border=True):
        card_header("02 · Applicability", "Development-range diagnosis", "Position of each input relative to the 40 development cases.")
        st.markdown(f"Overall status: {status_badge(domain['overall_status'])}", unsafe_allow_html=True)
        for feature in predictor.features:
            st.markdown(
                domain_row(feature, values[feature], metadata["feature_ranges"][feature], domain[feature]),
                unsafe_allow_html=True,
            )
        if domain["overall_status"] == "Outside range":
            st.warning("One or more inputs require extrapolation. Interpret the estimates cautiously.")
        elif domain["overall_status"] == "Near boundary":
            st.info("At least one input lies near the edge of the development distribution.")
        else:
            st.success("All inputs lie within the central development range.")

for col, target, color in [(qp_col, "Qp", "#4c9f9b"), (bave_col, "Bave", "#a66c9f")]:
    bundle = bundles[target]
    with col:
        with st.container(border=True):
            symbol = "Qp" if target == "Qp" else "Bave"
            card_header(f"03 · {symbol}", f"{symbol} prediction decomposition", "Empirical estimate plus learned residual correction.")
            st.metric(f"EFG-RXGB {symbol}", f"{bundle.final:,.2f} {bundle.unit}", f"Residual {bundle.residual:+,.2f}")
            st.plotly_chart(decomposition_figure(bundle, color), use_container_width=True, config={"displayModeBar": False})

compare_col, batch_col, info_col = st.columns([1.45, 1.05, 0.9], gap="medium")
with compare_col:
    with st.container(border=True):
        card_header("04 · Comparison", "Three-model comparison", "Qₚ and Bₐᵥₑ are shown together in their native units; no panel switching is required.")
        st.plotly_chart(comparison_figure(bundles), use_container_width=True, config={"displayModeBar": False})

with batch_col:
    with st.container(border=True):
        card_header("05 · Batch", "CSV screening", "Upload columns hd, hw, hb, S and Vw; download predictions with applicability flags.")
        uploaded = st.file_uploader("Batch input (.csv)", type=["csv"], label_visibility="collapsed")
        template = pd.DataFrame([{feature: defaults[feature] for feature in predictor.features}])
        st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8-sig"), "serra_input_template.csv", "text/csv")
        if uploaded is not None:
            try:
                batch = pd.read_csv(uploaded)
                results = predictor.predict_frame(batch)
                st.success(f"Processed {len(results)} cases.")
                st.dataframe(results.head(8), use_container_width=True, height=180)
                st.download_button(
                    "Download predictions",
                    results.to_csv(index=False).encode("utf-8-sig"),
                    "serra_efg_rxgb_predictions.csv",
                    "text/csv",
                )
            except Exception as exc:
                st.error(str(exc))
with info_col:
    with st.container(border=True):
        card_header("06 · Traceability", "Model record", "Deployment metadata retained with every prediction export.")
        st.markdown(
            f"""
            <div class="tiny-note">
            <strong>Version</strong><br>{metadata['model_version']}<br><br>
            <strong>Release</strong><br>{metadata['release_date']}<br><br>
            <strong>Development cases</strong><br>{metadata['development_cases']}<br><br>
            <strong>Targets</strong><br>Qₚ and Bₐᵥₑ<br><br>
            <strong>Use boundary</strong><br>Preliminary parameter estimation; not a substitute for breach-process or inundation modelling.
            </div>
            """,
            unsafe_allow_html=True,
        )

st.caption("EFG-RXGB research prototype · Inputs are processed only for prediction and are not stored by this application.")
