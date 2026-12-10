"""Shared colors for model comparisons across the benchmark workspace."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from slmbench.report import ASSETS as REPORT_ASSETS

LIGHT_SERIES = ["#638138", "#277d78", "#ab622b", "#7762a1"]
DARK_SERIES = ["#d4ee91", "#83c9be", "#edb685", "#c4b3ed"]
# Sequential green ramp (light → dark) for magnitude, e.g. the accuracy heatmap.
HEAT_RAMP = ["#f0f5df", "#d7e8bc", "#a7cc99", "#76ac83", "#4c876c", "#2a6651", "#174032"]


@dataclass(frozen=True)
class Palette:
    dark: bool
    series: list[str]
    surface: str
    text: str
    muted: str
    grid: str

    def color_map(self, keys: list[str]) -> dict[str, str]:
        """Fixed slot per model in selection order; a model keeps its color across every chart."""
        return {k: self.series[i % len(self.series)] for i, k in enumerate(keys)}


def palette() -> Palette:
    dark = False
    try:
        dark = (st.context.theme.type or "light") == "dark"
    except Exception:
        pass
    if dark:
        return Palette(True, DARK_SERIES, "#0e1117", "#f0efec", "#898781", "#2c2c2a")
    return Palette(False, LIGHT_SERIES, "#ffffff", "#0b0b0b", "#898781", "#e1e0d9")


def inject_css() -> None:
    assets = Path(__file__).with_name("assets")
    overrides = ""
    if palette().dark:
        overrides = ":root{--bench-text:#f0f5ef;--bench-muted:#b6c4bc;--bench-rule:#415449;--bench-sheet:#25352c;--bench-paper:#1a281f;--bench-green:#9cceae}"
    st.html(f"<style>{(REPORT_ASSETS / 'report.css').read_text()}{(assets / 'workspace.css').read_text()}{overrides}</style>")
