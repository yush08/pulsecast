"""PulseCast dashboard: forecasts, model accuracy, and a chat panel for the agent.

Run from the repo root:   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import theme  # noqa: E402
from pulsecast import config, db  # noqa: E402
from pulsecast.forecast import BASELINES, MODEL  # noqa: E402

st.set_page_config(page_title="PulseCast", page_icon="🌫️", layout="wide")
st.html(theme.CSS)


@st.cache_data
def load(path: str, modified: float) -> dict:
    """Cached until the database file changes, so a refresh shows up without a restart."""
    con = db.connect(read_only=True)
    out = {
        "daily": con.execute("SELECT city, date, pm25 FROM pm25_daily WHERE pm25 IS NOT NULL ORDER BY city, date").df(),
        "fc": con.execute("SELECT * FROM forecasts ORDER BY city, date").df(),
        "metrics": con.execute("SELECT * FROM backtest_metrics").df(),
        "window": db.backtest_window(con),
        "seasons": db.errors_by_season(con),
        "alert_scores": db.alert_scores(con),
        "reliability": db.alert_reliability(con),
    }
    con.close()
    for k in ("daily", "fc"):
        out[k]["date"] = pd.to_datetime(out[k]["date"])
    return out


if not config.DB_PATH.exists():
    st.error(f"No database yet. Run `python run_pipeline.py{' --refresh' if config.LIVE else ''}` first.")
    st.stop()

data = load(str(config.DB_PATH), config.DB_PATH.stat().st_mtime)
daily, fc, metrics = data["daily"], data["fc"], data["metrics"]
last_day = daily.date.max()
color_scale = alt.Scale(domain=list(theme.CITY_COLORS_DARK), range=list(theme.CITY_COLORS_DARK.values()))

st.html(theme.header(
    "Air quality · 5 Indian cities",
    "PulseCast",
    f"PM2.5 history to {last_day:%d %b %Y}, forecast to {fc.date.max():%d %b %Y}. Source: {config.DATA_SOURCE}.",
    "LIVE DATA" if config.LIVE else "HISTORICAL DATA",
    config.LIVE,
))
if config.LIVE:
    age = (pd.Timestamp(date.today()) - last_day).days
    if age > 3:
        st.warning(f"The latest reading is {age} days old. Run `python run_pipeline.py --refresh` to update.")

with st.sidebar:
    st.header("Filters")
    cities = st.multiselect("Cities", config.CITIES, default=config.CITIES)
    horizon = st.slider("Forecast days", 1, config.FORECAST_DAYS, 7)
    lookback = st.slider("History to show (days)", 30, 365, 90)

tab_fc, tab_acc, tab_chat = st.tabs(["Forecast", "Model accuracy", "Ask PulseCast"])

with tab_fc:
    week = fc[fc.city.isin(cities)].groupby("city").head(horizon)
    if week.empty:
        st.info("Pick at least one city in the sidebar.")
    else:
        st.caption(f"Average forecast PM2.5, {week.date.min():%d %b} to {week.date.max():%d %b %Y}, worst city first")
        ranking = week.groupby("city").yhat.mean().sort_values(ascending=False)
        recent = daily.groupby("city").tail(7).groupby("city").pm25.mean()
        alert_days = week[week.poor_air_chance >= config.ALERT_CHANCE].groupby("city").size()
        st.html(theme.kpi_grid([theme.kpi(c, v, config.pm25_category(v), recent[c], int(alert_days.get(c, 0))) for c, v in ranking.items()]))

        chances = fc[fc.city.isin(cities) & fc.poor_air_chance.notna()].copy()
        chances["day"] = chances.date.dt.strftime("%a %d")
        chances["percent"] = (chances.poor_air_chance * 100).round().clip(1, 99)
        chances["label"] = chances.percent.map("{:.0f}%".format) + chances.poor_air_chance.ge(config.ALERT_CHANCE).map({True: " ⚠", False: ""})
        with st.container(border=True):
            st.markdown("**Chance of poor air, next 7 days**")
            st.caption(f"How likely the day's average is above {config.ALERT_LEVEL} µg/m³ (CPCB Poor or worse). ⚠ marks an alert: {config.ALERT_CHANCE:.0%} or more.")
            grid = alt.Chart(chances).encode(
                x=alt.X("day:N", sort=alt.EncodingSortField("date"), title=None, axis=alt.Axis(labelAngle=0, orient="top", domain=False, ticks=False)),
                y=alt.Y("city:N", sort=list(ranking.index), title=None, axis=alt.Axis(domain=False, ticks=False)),
                tooltip=["city", alt.Tooltip("date:T"), alt.Tooltip("percent:Q", title="chance of poor air (%)"), alt.Tooltip("yhat:Q", title="forecast (µg/m³)", format=".0f")],
            )
            cells = grid.mark_rect(cornerRadius=4, stroke="#121218", strokeWidth=3).encode(
                color=alt.Color("percent:Q", legend=None, scale=alt.Scale(domain=[0, 100], range=["#1d1b2b", "#6a5cd6"]))
            )
            text = grid.mark_text(fontSize=13, color="#f1eff6").encode(text="label:N")
            past = data["alert_scores"]
            past = past[(past.rule == db.ALERT_RULES[MODEL]) & past.city.isin(chances[chances.poor_air_chance >= config.ALERT_CHANCE].city)]
            st.altair_chart(theme.style_chart((cells + text).properties(height=44 * chances.city.nunique() + 30)), width="stretch", theme=None)
            if len(past):
                st.caption("How past alerts did in the backtest: " + "; ".join(f"{r.city}, {r.hits} of {r.alerts} came true" for r in past.itertuples()) + ".")

        with st.container(border=True):
            st.markdown("**Measured and forecast PM2.5**")
            st.caption("Solid lines are measured values. Dashed lines are the forecast, with its 80% range shaded.")
            hist = daily[(daily.city.isin(cities)) & (daily.date >= last_day - pd.Timedelta(days=lookback))]
            base = alt.Chart(hist).mark_line(strokeWidth=2).encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(grid=False)),
                y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)"),
                color=alt.Color("city:N", scale=color_scale, title=None),
                tooltip=["city", alt.Tooltip("date:T"), alt.Tooltip("pm25:Q", title="measured", format=".0f")],
            )
            band = alt.Chart(week).mark_area(opacity=0.14).encode(
                x="date:T", y="yhat_lower:Q", y2="yhat_upper:Q", color=alt.Color("city:N", scale=color_scale, title=None)
            )
            line = alt.Chart(week).mark_line(strokeWidth=2, strokeDash=[5, 3]).encode(
                x="date:T", y="yhat:Q", color=alt.Color("city:N", scale=color_scale, title=None),
                tooltip=["city", alt.Tooltip("date:T"), alt.Tooltip("yhat:Q", title="forecast", format=".0f"),
                         alt.Tooltip("yhat_lower:Q", title="low", format=".0f"), alt.Tooltip("yhat_upper:Q", title="high", format=".0f"), "category"],
            )
            st.altair_chart(theme.style_chart((band + base + line).properties(height=380).interactive()), width="stretch", theme=None)
        with st.expander("Forecast table"):
            st.dataframe(
                week[["city", "date", "yhat", "yhat_lower", "yhat_upper", "category"]],
                hide_index=True,
                column_config={
                    "city": "City", "date": st.column_config.DateColumn("Date", format="D MMM YYYY"),
                    "yhat": st.column_config.NumberColumn("Forecast (µg/m³)", format="%.0f"),
                    "yhat_lower": st.column_config.NumberColumn("Low", format="%.0f"),
                    "yhat_upper": st.column_config.NumberColumn("High", format="%.0f"), "category": "Category",
                },
            )

with tab_acc:
    st.subheader("How good is the forecast?")
    if metrics.empty:
        st.info("The backtest hasn't been run. Run `python run_pipeline.py` without `--skip-backtest` to see accuracy.")
    else:
        st.write(
            f"Rolling-origin backtest: for {data['window']}, each model forecast the next 7 days "
            "using only earlier data. Errors are mean absolute error (MAE) in µg/m³; lower is better."
        )
        order = ["All cities", *config.CITIES]
        scores = metrics.assign(city=metrics.city.replace("ALL", "All cities"), model_name=metrics.model.map(theme.MODEL_NAMES))
        names = list(theme.MODEL_NAMES.values())
        with st.container(border=True):
            st.markdown("**Average error by city**")
            bars = alt.Chart(scores).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("city:N", sort=order, title=None, axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.25)),
                xOffset=alt.XOffset("model_name:N", sort=names, scale=alt.Scale(paddingInner=0.12)),
                y=alt.Y("mae:Q", title="MAE (µg/m³)"),
                color=alt.Color("model_name:N", sort=names, title=None, scale=alt.Scale(domain=names, range=[theme.MODEL_COLORS[m] for m in theme.MODEL_NAMES])),
                tooltip=[alt.Tooltip("city:N"), alt.Tooltip("model_name:N", title="model"), alt.Tooltip("mae:Q", title="MAE", format=".1f")],
            )
            st.altair_chart(theme.style_chart(bars.properties(height=320)), width="stretch", theme=None)
        pivot = scores.pivot(index="city", columns="model_name", values="mae").reindex(index=order, columns=names)
        pivot.index.name = pivot.columns.name = None
        st.dataframe(pivot.style.format("{:.1f}").highlight_min(axis=1, props="background-color: #5545bd; color: #ffffff"), width="stretch")
        st.caption("The best score in each row is highlighted. These are year-round figures.")

        seasons = data["seasons"].assign(city=lambda d: d.city.replace("ALL", "All cities"))
        ours = seasons[seasons.model == MODEL]
        best = seasons[seasons.model.isin(BASELINES)].groupby(["city", "season"]).mae.min().rename("best_simple").reset_index()
        by_season = ours.merge(best, on=["city", "season"])
        by_season["pct"] = by_season.mae / by_season.mean_actual
        season_names = [config.WINTER, config.REST_OF_YEAR]
        with st.container(border=True):
            st.markdown("**PulseCast's error in winter and the rest of the year**")
            next_season = config.season(fc.date.min())
            st.caption(f"The forecast now showing starts in: {next_season}. Use that season's error to judge it.")
            bars = alt.Chart(by_season).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("city:N", sort=order, title=None, axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.4)),
                xOffset=alt.XOffset("season:N", sort=season_names, scale=alt.Scale(paddingInner=0.08)),
                y=alt.Y("mae:Q", title="MAE (µg/m³)"),
                color=alt.Color("season:N", sort=season_names, title=None, scale=alt.Scale(domain=season_names, range=theme.SEASON_COLORS)),
                tooltip=[alt.Tooltip("city:N"), alt.Tooltip("season:N"), alt.Tooltip("mae:Q", title="PulseCast MAE", format=".1f"),
                         alt.Tooltip("best_simple:Q", title="best simple guess", format=".1f"),
                         alt.Tooltip("mean_actual:Q", title="average measured", format=".0f"), alt.Tooltip("n:Q", title="scored readings")],
            )
            st.altair_chart(theme.style_chart(bars.properties(height=300)), width="stretch", theme=None)
        table = by_season.sort_values("season", key=lambda s: s.map(season_names.index)).sort_values("city", key=lambda s: s.map(order.index), kind="stable")
        st.dataframe(
            table.assign(season=table.season.str.split(" (", regex=False).str[0])[["city", "season", "mae", "best_simple", "pct"]],
            hide_index=True,
            width="stretch",
            height=35 * (len(table) + 1) + 3,
            column_config={
                "city": "City", "season": "Season",
                "mae": st.column_config.NumberColumn("PulseCast", format="%.1f"),
                "best_simple": st.column_config.NumberColumn("Best simple", format="%.1f"),
                "pct": st.column_config.NumberColumn("Error %", format="percent", help="PulseCast's error divided by the average measured PM2.5 in that season"),
            },
        )

        st.subheader("How good are the alerts?")
        st.write("Would an alert have been showing on days that turned out Poor or worse? Same backtest, up to 7 days ahead. "
                 "The simple rule warns for the whole week whenever the latest reading was already Poor.")
        order_of = {c: i for i, c in enumerate(order)}
        scores = data["alert_scores"].assign(city=lambda d: d.city.replace("ALL", "All cities"))
        scores = scores[scores.poor_days + scores.alerts > 0].sort_values("city", key=lambda s: s.map(order_of), kind="stable")
        percent = {"caught": st.column_config.NumberColumn("Caught", format="percent", help="Share of Poor-or-worse days that had an alert"),
                   "right": st.column_config.NumberColumn("Came true", format="percent", help="Share of alerts followed by a Poor-or-worse day")}
        st.dataframe(
            scores[["city", "rule", "poor_days", "alerts", "caught", "right"]].round({"caught": 2, "right": 2}), hide_index=True, width="stretch",
            height=35 * (len(scores) + 1) + 3,
            column_config={"city": "City", "rule": "Rule", "poor_days": "Poor days", "alerts": "Alerts", **percent},
        )
        st.markdown("**When PulseCast gave a chance, how often did it happen?**")
        st.dataframe(
            data["reliability"].round(2), hide_index=True, width="stretch",
            column_config={"forecast_chance": "Chance given", "days": "Days", "average_chance": st.column_config.NumberColumn("Average chance", format="percent"),
                           "happened": st.column_config.NumberColumn("Happened", format="percent")},
        )
        st.caption("A well-judged forecast has similar numbers in the last two columns.")

with tab_chat:
    st.subheader("Ask PulseCast")
    using_ollama = config.LLM_PROVIDER == "ollama"
    st.caption(f"Answered by {config.OLLAMA_MODEL + ' on this computer' if using_ollama else config.CLAUDE_MODEL}, using the data in this dashboard.")
    st.caption('Try: "Which city is worst next week, and why?" or "In which month is Delhi\'s air usually worst?"')
    if "chat" not in st.session_state:
        st.session_state.chat, st.session_state.api_messages = [], []
    for role, text in st.session_state.chat:
        st.chat_message(role).write(text)
    prompt = st.chat_input("Ask about forecasts, history or accuracy")
    if prompt:
        st.chat_message("user").write(prompt)
        st.session_state.chat.append(("user", prompt))
        try:
            from pulsecast.agent import ask

            with st.spinner("Checking the data..."):
                result = ask(prompt, history=st.session_state.api_messages)
            st.session_state.api_messages = result.messages
            answer = result.answer
            if result.tool_calls:
                answer += "\n\n" + "  \n".join(f"`{c['name']}({c['input']})`" for c in result.tool_calls)
        except Exception as exc:  # missing key, network, etc.
            hint = "" if using_ollama else " Check ANTHROPIC_API_KEY in .env."
            answer = f"The agent isn't available: {type(exc).__name__}: {exc}{hint}"
        st.chat_message("assistant").write(answer)
        st.session_state.chat.append(("assistant", answer))
