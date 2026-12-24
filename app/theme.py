"""Dashboard styling, borrowed from the GreenOps AI console. Base colours and fonts are in .streamlit/config.toml."""
from __future__ import annotations

from html import escape

# City colours stepped for a dark background (charts.py has the light-background set for the PNGs)
CITY_COLORS_DARK = dict(zip(["Delhi", "Lucknow", "Chennai", "Hyderabad", "Bengaluru"], "#338ced,#e76624,#00a888,#d28e05,#e24d8b".split(",")))
MODEL_COLORS = {"pulsecast": "#978bf6", "prophet": "#5d50c4", "persistence": "#a3a1ae", "mean_7d": "#7b7987", "seasonal_naive": "#565462"}
SEASON_COLORS = ["#978bf6", "#5d50c4"]  # winter, rest of year
MODEL_NAMES = {"pulsecast": "PulseCast", "prophet": "Prophet only", "persistence": "Last day", "mean_7d": "7-day mean", "seasonal_naive": "Last week"}

CSS = """
<style>
[data-testid="stMain"] {background: radial-gradient(ellipse at 67% -28%, rgba(91,73,168,.20), transparent 45%);}
[data-testid="stMainBlockContainer"] {max-width: 1280px; padding-top: 4.5rem;}
[data-testid="stHeader"] {background: rgba(11,11,16,.72); backdrop-filter: blur(14px);}
.pc-head {display:flex; justify-content:space-between; align-items:flex-end; gap:20px; flex-wrap:wrap;}
.pc-eyebrow {font:12px 'DM Mono',monospace; letter-spacing:.12em; color:#9896a5; text-transform:uppercase;}
.pc-title {font:400 52px/1.1 'Instrument Serif',Georgia,serif; color:#f3f0f7; margin:6px 0 4px;}
.pc-sub {font-size:14px; color:#a3a1ae;}
.pc-tag {font:12px 'DM Mono',monospace; padding:5px 10px; border:1px solid; border-radius:20px; white-space:nowrap;}
.pc-tag.live {color:#9cc9ab; border-color:#3b5444; background:#1a251e;}
.pc-tag.sample {color:#dfc18c; border-color:#514832; background:#242016;}
.pc-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:13px;}
.pc-kpi {border:1px solid #292831; background:linear-gradient(145deg,#15151d,#121218); border-radius:10px; padding:16px 18px;}
.pc-kpi-label {font-size:14px; color:#c6c4ce; display:flex; align-items:center; gap:8px;}
.pc-swatch {width:9px; height:9px; border-radius:2px; flex:none;}
.pc-kpi-value {font:28px 'DM Mono',monospace; letter-spacing:-1px; margin:10px 0 8px; color:#f0eef5; white-space:nowrap;}
.pc-kpi-value small {font-size:13px; color:#aaa8b5; letter-spacing:0; margin-left:5px;}
.pc-status {display:inline-block; font-size:12px; border:1px solid; border-radius:4px; padding:2px 7px;}
.pc-alert {font-size:12px; color:#efb3b1; margin-top:9px;}
.pc-foot {font-size:12px; color:#9896a5; margin-top:9px;}
</style>
"""

# (text, border, background) per CPCB category. The category name is always shown, so colour is never the only cue.
_STATUS = {
    "Good": ("#9cc9ab", "#3b5444", "#1a251e"),
    "Satisfactory": ("#c5cf93", "#4a5038", "#20231a"),
    "Moderate": ("#dfc18c", "#514832", "#242016"),
    "Poor": ("#e5ac80", "#5a4231", "#2a1f17"),
    "Very Poor": ("#e79a98", "#5d3d3d", "#2b1e1f"),
    "Severe": ("#f0a3c4", "#663a50", "#301b26"),
}


def header(eyebrow: str, title: str, subtitle: str, tag: str, live: bool) -> str:
    return (
        f'<div class="pc-head"><div><div class="pc-eyebrow">{escape(eyebrow)}</div><div class="pc-title" role="heading" aria-level="1">{escape(title)}</div>'
        f'<div class="pc-sub">{escape(subtitle)}</div></div><span class="pc-tag {"live" if live else "sample"}">{escape(tag)}</span></div>'
    )


def kpi(city: str, value: float, category: str, recent: float, alert_days: int) -> str:
    text, border, background = _STATUS[category]
    alert = f'<div class="pc-alert">⚠ Poor-air alert on {alert_days} day{"s" if alert_days > 1 else ""}</div>' if alert_days else ""
    return (
        f'<div class="pc-kpi"><div class="pc-kpi-label"><span class="pc-swatch" style="background:{CITY_COLORS_DARK[city]}"></span>{escape(city)}</div>'
        f'<div class="pc-kpi-value">{value:.0f}<small>µg/m³</small></div>'
        f'<span class="pc-status" style="color:{text};border-color:{border};background:{background}">{escape(category)}</span>'
        f'{alert}<div class="pc-foot">Last 7 readings: {recent:.0f}</div></div>'
    )


def kpi_grid(cards: list[str]) -> str:
    return f'<div class="pc-grid">{"".join(cards)}</div>'


def style_chart(chart):
    """Recessive grid and axes on the panel background."""
    return (
        chart.configure(background="transparent", font="DM Sans")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#25242d", domainColor="#3a3944", tickColor="#3a3944", labelColor="#a3a1ae", titleColor="#a3a1ae", labelFontSize=12, titleFontSize=12)
        .configure_legend(labelColor="#dedce6", orient="top", labelFontSize=13, symbolOpacity=1)
    )
