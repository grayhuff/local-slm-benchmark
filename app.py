"""Local SLM Benchmark & Cost Dashboard — Streamlit entry point.

streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dashboard import views
from dashboard.sidebar import cached_ollama_status, render_sidebar
from dashboard.theme import inject_css, palette
from slmbench import report
from slmbench.config import load_env, ollama_base_url
from slmbench.costs import PricingTable
from slmbench.providers import remote_availability

st.set_page_config(page_title="Local SLM Benchmark", page_icon=":material/speed:", layout="wide")
load_env()
inject_css()


def init_state() -> None:
    if "pricing" not in st.session_state:
        try:
            st.session_state.pricing = PricingTable.from_file()
        except Exception as exc:
            st.error(f"Couldn't read config/pricing.json ({exc}). Costs will show as n/a until it's fixed.")
            st.session_state.pricing = PricingTable(prices=[])
    if "demo_mode" not in st.session_state:
        # First visit with nothing set up: start in demo mode so "Run" works immediately.
        nothing_configured = not cached_ollama_status(ollama_base_url()).running and not any(
            a.usable for a in remote_availability()
        )
        st.session_state.demo_mode = nothing_configured
    st.session_state.setdefault("result", None)


init_state()
pricing: PricingTable = st.session_state.pricing
cfg = render_sidebar(pricing)
with st.container(horizontal=True, vertical_alignment="center", key="bench_toolbar"):
    with st.container(width="stretch"):
        st.html(f'<div class="bench-brand">{report.LOGO}Local SLM<span>/</span><small>Benchmarks</small></div>')
    run_clicked = st.button("Run benchmark", type="primary", icon=":material/play_arrow:", disabled=bool(cfg.problems))
if cfg.problems:
    st.caption("Run setup · " + " ".join(cfg.problems))
if run_clicked:
    result = views.run_benchmark(cfg, pricing)
    if result is not None:
        st.session_state.result = result
        st.session_state.bench_view = "Overview"

result = st.session_state.result
ctx = views.ViewContext.build(result, pricing, cfg.energy, palette(), cfg.tolerance) if result else None
display = (
    report.from_run(result, ctx.df, ctx.summary, cfg.energy, pricing.meta.get("last_verified", "unknown"))
    if ctx
    else report.Report.reference()
)
views.render_header(display)
tabs = st.tabs(
    ["Overview", "Results", "Accuracy", "Hybrid router", "History", "Pricing", "Privacy"], key="bench_view", on_change="rerun"
)
with tabs[0]:
    if ctx:
        views.render_overview(ctx, display)
    else:
        views.render_reference(display)
with tabs[1]:
    if ctx:
        views.render_results(ctx, display)
    else:
        st.subheader("Model measurements")
        st.html(report.model_table(display))
        views.report_download(display, "m2_pro")
        st.caption("This reference contains aggregate measurements. Run a benchmark to inspect individual answers.")
with tabs[2]:
    if ctx:
        views.render_accuracy(ctx)
    else:
        st.subheader("Accuracy by task")
        st.html(report.task_table(display))
with tabs[3]:
    if ctx:
        views.render_router(ctx)
    else:
        st.info("Run a benchmark with two or more scored models to calculate a routing plan from their individual responses.")
with tabs[4]:
    views.render_history(pricing, cfg.energy)
with tabs[5]:
    views.render_pricing(pricing)
with tabs[6]:
    views.render_privacy(cfg.models, result)
