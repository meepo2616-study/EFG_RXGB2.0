from __future__ import annotations

import base64
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT = Path(__file__).resolve().parent


def apply_page_style(background_path: Path) -> None:
    encoded = base64.b64encode(background_path.read_bytes()).decode("ascii")
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&display=swap');
        :root {{ --ink:#16323b; --muted:#60727a; --teal:#397d7c; --sand:#b77b45; }}
        html, body, [class*="css"] {{ font-family:'Manrope','Arial',sans-serif; }}
        .stApp {{
            background: url("data:image/webp;base64,{encoded}") center center / cover fixed;
        }}
        .stApp::before {{
            content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
            background:rgba(248,250,249,.70);
        }}
        [data-testid="stHeader"] {{ background:rgba(0,0,0,0); }}
        [data-testid="stToolbar"] {{ visibility:hidden; }}
        .block-container {{ position:relative; z-index:1; max-width:1500px; padding-top:1.35rem; padding-bottom:2rem; }}
        .hero {{
            padding:1.2rem 1.4rem; border-radius:22px;
            background:rgba(255,255,255,.88); border:1px solid rgba(255,255,255,.94);
            box-shadow:0 18px 55px rgba(24,62,68,.10); backdrop-filter:blur(13px);
            margin-bottom:.85rem;
        }}
        .eyebrow {{ color:var(--teal); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }}
        .hero h1 {{ color:var(--ink); font-size:2rem; line-height:1.1; margin:.35rem 0 .35rem; letter-spacing:-.035em; }}
        .hero p {{ color:var(--muted); margin:0; max-width:78ch; font-size:.92rem; }}
        .glass-card {{
            background:rgba(255,255,255,.87); border:1px solid rgba(255,255,255,.95);
            border-radius:18px; padding:.9rem 1rem; box-shadow:0 12px 38px rgba(31,68,74,.08);
            backdrop-filter:blur(12px); min-height:100%;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background:rgba(255,255,255,.42); border:1px solid rgba(255,255,255,.72) !important;
            border-radius:18px !important; padding:.22rem .34rem;
            box-shadow:0 12px 38px rgba(31,68,74,.12); backdrop-filter:blur(2px);
        }}
        .section-kicker {{ color:var(--teal); font-weight:700; font-size:.82rem; letter-spacing:.12em; text-transform:uppercase; }}
        .section-title {{ color:var(--ink); font-weight:700; font-size:1.08rem; margin:.1rem 0 .25rem; }}
        .section-copy {{ color:var(--muted); font-size:.79rem; line-height:1.5; margin-bottom:.45rem; }}
        .status {{ display:inline-block; padding:.25rem .56rem; border-radius:999px; font-size:.72rem; font-weight:700; }}
        .status-within {{ background:#dcefe7; color:#28634f; }}
        .status-boundary {{ background:#f6ead7; color:#8b5b28; }}
        .status-outside {{ background:#f6dddd; color:#8b3d3d; }}
        div[data-testid="stNumberInput"] input {{ background:rgba(255,255,255,.92); }}
        div[data-testid="stMetric"] {{
            background:rgba(255,255,255,.80); border:1px solid rgba(94,128,131,.16);
            padding:.55rem .7rem; border-radius:14px;
        }}
        div[data-testid="stMetricLabel"] {{ color:var(--muted); }}
        div[data-testid="stMetricValue"] {{ color:var(--ink); font-size:1.45rem; }}
        .domain-row {{ display:grid; grid-template-columns:38px 1fr 88px; gap:8px; align-items:center; margin:.34rem 0; font-size:.74rem; }}
        .domain-track {{ height:7px; background:#dce6e5; border-radius:999px; position:relative; overflow:visible; }}
        .domain-fill {{ position:absolute; left:0; top:0; height:7px; background:#70aaa4; border-radius:999px; }}
        .domain-dot {{ position:absolute; top:-3px; width:13px; height:13px; border-radius:50%; background:#1f6f73; border:2px solid white; box-shadow:0 1px 6px rgba(0,0,0,.18); }}
        .tiny-note {{ color:var(--muted); font-size:.70rem; line-height:1.45; }}
        .stButton > button, .stDownloadButton > button {{ border-radius:12px; border:1px solid #4b8584; color:#1d5557; font-weight:650; }}
        @media (max-width: 800px) {{ .hero h1 {{font-size:1.55rem;}} .block-container {{padding-left:.8rem;padding-right:.8rem;}} }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def card_header(kicker: str, title: str, copy: str = "") -> None:
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>'
        + (f'<div class="section-copy">{copy}</div>' if copy else ""),
        unsafe_allow_html=True,
    )


def status_badge(status: str) -> str:
    cls = {
        "Within range": "status-within",
        "Near boundary": "status-boundary",
        "Outside range": "status-outside",
    }[status]
    return f'<span class="status {cls}">{status}</span>'


def domain_row(feature: str, value: float, bounds: dict, status: str) -> str:
    span = max(bounds["max"] - bounds["min"], 1e-12)
    ratio = (value - bounds["min"]) / span
    position = min(100, max(0, ratio * 100))
    return (
        '<div class="domain-row">'
        f'<strong>{feature}</strong><div class="domain-track"><div class="domain-fill" style="width:{position:.1f}%"></div>'
        f'<div class="domain-dot" style="left:calc({position:.1f}% - 6px)"></div></div>{status_badge(status)}</div>'
    )


def decomposition_figure(bundle, color: str) -> go.Figure:
    values = [0.0, bundle.empirical, bundle.empirical + bundle.residual, bundle.final]
    low = min(values)
    high = max(values)
    padding = max((high - low) * 0.18, abs(high) * 0.08, 1.0)
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "total"],
            x=["Empirical", "Residual", "EFG-RXGB"],
            y=[bundle.empirical, bundle.residual, bundle.final],
            text=[f"{bundle.empirical:,.2f}", f"{bundle.residual:+,.2f}", f"{bundle.final:,.2f}"],
            textposition="outside",
            cliponaxis=False,
            connector={"line": {"color": "rgba(66,91,96,.35)"}},
            increasing={"marker": {"color": color}},
            decreasing={"marker": {"color": "#b66a62"}},
            totals={"marker": {"color": "#244c57"}},
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=18, r=12, t=42, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        yaxis_title=bundle.unit,
        font=dict(family="Manrope, Arial", size=11, color="#35525b"),
        xaxis=dict(showgrid=False),
        yaxis=dict(
            gridcolor="rgba(93,118,122,.14)",
            zerolinecolor="rgba(93,118,122,.25)",
            range=[min(0, low - padding * 0.25), high + padding],
        ),
    )
    return fig


def comparison_figure(bundles: dict) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(r"<i>Q</i><sub>p</sub> (m³/s)", r"<i>B</i><sub>ave</sub> (m)"),
        horizontal_spacing=0.16,
    )
    colors = {"Empirical relationship": "#777777", "Direct XGBoost": "#d3914a", "EFG-RXGB": "#397d7c"}
    for col, (target, bundle) in enumerate(bundles.items(), start=1):
        values = [bundle.empirical, bundle.direct, bundle.final]
        fig.add_trace(
            go.Bar(
                name=target,
                x=["Empirical relationship", "Direct XGBoost", "EFG-RXGB"],
                y=values,
                text=[f"{v:,.1f}" for v in values],
                textposition="outside",
                marker_color=[colors[x] for x in ["Empirical relationship", "Direct XGBoost", "EFG-RXGB"]],
                opacity=0.88,
                showlegend=False,
                cliponaxis=False,
            ),
            row=1,
            col=col,
        )
    fig.update_layout(
        height=245,
        margin=dict(l=18, r=12, t=34, b=25),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, Arial", size=10, color="#35525b"),
    )
    fig.update_yaxes(gridcolor="rgba(93,118,122,.14)", rangemode="tozero")
    fig.update_xaxes(tickangle=-12)
    return fig
