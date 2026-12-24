"""Shared chart styling so every figure in docs/img looks like one set."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed colour per city (categorical slots 1-5). A city keeps its colour in every chart.
CITY_COLORS = {
    "Delhi": "#257de0",
    "Lucknow": "#f47230",
    "Chennai": "#00b894",
    "Hyderabad": "#f2a600",
    "Bengaluru": "#ee7fac",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def style(ax, title: str, ylabel: str = "PM2.5 (µg/m³)") -> None:
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2)


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
