"""The hardware reference and downloadable reports share one aggregate-only view."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

import pandas as pd

from slmbench import analysis
from slmbench.config import PROJECT_ROOT
from slmbench.costs import EnergyConfig
from slmbench.runner import RunResult

ASSETS = Path(__file__).with_name("report_assets")
REPOSITORY = "https://github.com/grayhuff/local-slm-benchmark"
LOGO = '<span class="bench-mark" aria-hidden="true"><i></i><i></i><i></i></span>'
METRICS = {
    "tokens_per_s": ("Throughput", "tokens/s", "Higher is faster"),
    "accuracy": ("Accuracy", "%", "Higher is better"),
    "latency_p50": ("Latency", "s", "Lower is faster"),
    "cost_per_1k": ("Cost", "USD / 1k", "Lower is cheaper"),
}


@dataclass
class Report:
    title: str
    source: str
    description: str
    prompts: int
    repeats: int
    models: list[dict]
    categories: dict[str, dict]
    details: list

    @classmethod
    def reference(cls) -> Report:
        return cls(**json.loads((PROJECT_ROOT / "data" / "m2_reference.json").read_text()))


def from_run(run: RunResult, df: pd.DataFrame, summary: pd.DataFrame, energy: EnergyConfig, price_date: str) -> Report:
    cfg = run.config
    hardware = cfg.get("system") or {}
    details = [
        ("Run ID", run.run_id),
        ("Started", run.started_at),
        ("Benchmark host", hardware.get("cpu") or "Unrecorded"),
        (
            "Generation",
            f"Temperature {cfg.get('temperature', 'unrecorded')} · {cfg.get('max_tokens', 'unrecorded')} max output tokens",
        ),
        ("Scoring", f"Judge: {cfg.get('judge') or 'none'}. Accuracy averages successful, scored answers."),
        (
            "Cost basis",
            f"API price table dated {price_date}. "
            + (
                f"Local electricity estimated at {energy.watts:g} W and ${energy.usd_per_kwh:g}/kWh."
                if energy.enabled
                else "Local electricity excluded."
            ),
        ),
    ]
    if not summary.empty and summary["tokens_estimated"].any():
        details.append(("Token counts", "At least one provider omitted usage. Its token counts and costs are estimates."))
    cols = ["model", "model_key", "provider", "local", *METRICS, "latency_p95", "ttft_p50", "requests", "errors"]
    models = summary[cols].to_dict("records") if not summary.empty else []
    categories = analysis.category_accuracy(df, run.model_info).to_dict() if not df.empty else {}
    return Report(
        run.name or "Model benchmark",
        "Simulated run" if run.simulated else "Benchmark run",
        "Results from simulated models. Use these values to explore the dashboard."
        if run.simulated
        else "Measured responses from the models selected for this run.",
        cfg.get("n_prompts", df["prompt_id"].nunique() if not df.empty else 0),
        cfg.get("repeats", 1),
        models,
        categories,
        details,
    )


def measure(key: str, value) -> str:
    if pd.isna(value):
        return "Unavailable"
    if key == "accuracy":
        return f"{value:.0%}"
    if key == "tokens_per_s":
        return f"{value:,.0f}"
    if key == "cost_per_1k":
        return analysis.fmt_usd(value).rstrip("0").rstrip(".") if 0 < value < 1 else analysis.fmt_usd(value)
    return f"{value:.2f} s"


def metadata(report: Report) -> str:
    totals = (
        ("Models", len(report.models)),
        ("Prompts", report.prompts),
        ("Repeats", report.repeats),
        ("Requests", sum(m["requests"] for m in report.models)),
        ("Errors", sum(m["errors"] for m in report.models)),
    )
    return (
        '<dl class="bench-meta">'
        + "".join(f"<div><dt>{name}</dt><dd>{escape(str(value))}</dd></div>" for name, value in totals)
        + "</dl>"
    )


def _chart(report: Report) -> str:
    controls, panels = [], []
    for idx, (key, (label, unit, direction)) in enumerate(METRICS.items()):
        controls.append(
            f'<label><input type="radio" name="bench-metric" value="{key}" {"checked" if idx == 0 else ""}><span>{label}</span></label>'
        )
        values = [m[key] for m in report.models if pd.notna(m[key])]
        maximum = max(values, default=0)
        if key == "accuracy":
            domain = 1.0
        elif maximum > 0:
            step = 10 ** math.floor(math.log10(maximum))
            domain = math.ceil(maximum / step) * step
        else:
            domain = 1.0
        rows = []
        for i, m in enumerate(report.models):
            value = m[key]
            width = 0 if pd.isna(value) else 100 * value / domain
            rows.append(
                f'<div class="bench-bar-row"><div class="bench-bar-heading"><b>{escape(m["model"])}</b>'
                f"<strong>{measure(key, value)}</strong></div>"
                f'<div class="bench-track"><i class="bench-ink-{i % 4}" style="width:{width:.4f}%"></i></div></div>'
            )
        panels.append(
            f'<div class="bench-bars" data-metric="{key}"><div class="bench-axis"><span>{direction}</span>'
            f"<span>{unit}</span></div>{''.join(rows)}"
            f'<div class="bench-scale"><span>0</span><span>{measure(key, domain)}</span></div></div>'
        )
    return (
        '<section class="bench-chart"><div class="bench-chart-title">'
        '<h2>Model comparison</h2></div><fieldset class="bench-switch"><legend>Comparison metric</legend>'
        + "".join(controls)
        + "</fieldset>"
        + "".join(panels)
        + "</section>"
    )


def overview(report: Report) -> str:
    leaders = []
    for key, label, pick in [
        ("accuracy", "Highest accuracy", max),
        ("latency_p50", "Fastest response", min),
        ("cost_per_1k", "Lowest cost / 1k", min),
    ]:
        valid = [m for m in report.models if pd.notna(m[key])]
        best = pick((m[key] for m in valid), default=None)
        names = " · ".join(escape(m["model"]) for m in valid if m[key] == best)
        leaders.append(
            f'<div class="bench-leader"><div><span>{label}</span><small>{names or "Insufficient data"}</small></div>'
            f"<strong>{measure(key, best) if best is not None else '—'}</strong></div>"
        )
    return (
        '<div class="bench-overview">'
        + _chart(report)
        + '<section class="bench-leaders"><h2>Run leaders</h2>'
        + "".join(leaders)
        + "</section></div>"
    )


def _table(headers: list[str], rows: list[list[str]], label: str) -> str:
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        '<tr><th scope="row">' + escape(row[0]) + "</th>" + "".join(f"<td>{escape(v)}</td>" for v in row[1:]) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="bench-table-scroll" tabindex="0" role="region" aria-label="{label}"><table>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def model_table(report: Report) -> str:
    rows = [
        [
            m["model"],
            "On-device" if m["local"] else m["provider"],
            *[measure(k, m[k]) for k in ("accuracy", "tokens_per_s", "latency_p50", "latency_p95", "ttft_p50", "cost_per_1k")],
            str(m["errors"]),
        ]
        for m in report.models
    ]
    return _table(
        ["Model", "Runtime", "Accuracy", "Tokens/s", "Latency p50", "Latency p95", "First token p50", "Cost / 1k", "Errors"],
        rows,
        "Model measurements",
    )


def task_table(report: Report) -> str:
    if not report.categories:
        return "<p>No scored categories in this run.</p>"
    rows = [
        [cat.replace("_", " ").capitalize(), *[measure("accuracy", scores.get(m["model_key"])) for m in report.models]]
        for cat, scores in report.categories.items()
    ]
    return _table(["Category", *[m["model"] for m in report.models]], rows, "Accuracy by task")


def details_list(report: Report) -> str:
    return (
        '<dl class="bench-details">'
        + "".join(f"<div><dt>{escape(str(label))}</dt><dd>{escape(str(value))}</dd></div>" for label, value in report.details)
        + "</dl>"
    )


def volume_estimate(report: Report, requests: int) -> str:
    cards = []
    for model in report.models:
        rate = model["cost_per_1k"]
        amount = measure("cost_per_1k", rate * requests / 1000) if pd.notna(rate) else "Unavailable"
        rate_attr = f' data-rate="{float(rate)}"' if pd.notna(rate) else ""
        cards.append(f"<div><span>{escape(model['model'])}</span><output{rate_attr}>{amount}</output></div>")
    return '<div class="bench-estimates">' + "".join(cards) + "</div>"


VOLUME_NOTE = "Projects each model’s per-request cost at the same prompt and output mix. Includes only the API token fees and the configured local electricity estimate. Hardware purchase and idle time are excluded."


def document(report: Report) -> str:
    css = (ASSETS / "report.css").read_text()
    title = escape(report.title)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Local SLM</title><style>{css}</style></head>
<body class="bench-paper"><a class="bench-skip" href="#overview">Skip to report</a>
<header class="bench-top"><div class="bench-wrap bench-nav">
<a class="bench-brand" href="#overview">{LOGO}Local SLM<span>/</span><small>Benchmarks</small></a>
<nav aria-label="Report"><a href="#measurements">Measurements</a><a href="#tasks">Task accuracy</a><a href="#volume">Cost estimate</a></nav>
<button onclick="window.print()">Print report</button></div></header>
<main class="bench-wrap bench-report" id="overview">
<div class="bench-intro"><div class="bench-provenance">{escape(report.source)}</div>
<h1>{title}</h1><p>{escape(report.description)}</p></div>
{metadata(report)}{overview(report)}
<section id="measurements" class="bench-section"><h2>Model measurements</h2>{model_table(report)}</section>
<section id="tasks" class="bench-section"><h2>Accuracy by task</h2>{task_table(report)}</section>
<section id="volume" class="bench-section"><h2>Cost at your volume</h2>
<div class="bench-volume"><label for="requests">Monthly requests</label>
<input id="requests" type="number" value="100000" step="1" min="0" max="1000000000000" required inputmode="numeric">
{volume_estimate(report, 100000)}<p>{VOLUME_NOTE}</p></div></section>
<section id="details" class="bench-section"><h2>Run details</h2>{details_list(report)}</section>
<footer>Local SLM Benchmark <a href="{REPOSITORY}">Source on GitHub</a></footer></main>
<script>{(ASSETS / "volume.js").read_text()}</script></body></html>"""
