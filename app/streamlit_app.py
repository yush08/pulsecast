"""PulseCast dashboard: forecasts, model accuracy, and a chat panel for the agent.

Run from the repo root:   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pulsecast import config, db  # noqa: E402
from pulsecast.charts import CITY_COLORS  # noqa: E402

st.set_page_config(page_title="PulseCast", page_icon="🌫️", layout="wide")


@st.cache_data
def load() -> dict[str, pd.DataFrame]:
    con = db.connect(read_only=True)
    out = {
        "daily": con.execute("SELECT city, date, pm25 FROM pm25_daily WHERE pm25 IS NOT NULL").df(),
        "fc": con.execute("SELECT * FROM forecasts ORDER BY city, date").df(),
        "metrics": con.execute("SELECT * FROM backtest_metrics").df(),
    }
    con.close()
    for k in ("daily", "fc"):
        out[k]["date"] = pd.to_datetime(out[k]["date"])
    return out


if not config.DB_PATH.exists():
    st.error("No database yet. Run `python run_pipeline.py` first.")
    st.stop()

data = load()
daily, fc, metrics = data["daily"], data["fc"], data["metrics"]
color_scale = alt.Scale(domain=list(CITY_COLORS), range=list(CITY_COLORS.values()))

st.title("PulseCast")
st.caption(
    f"PM2.5 forecasts for 5 Indian cities. History runs to {daily.date.max():%d %b %Y}; "
    f"the forecast covers {fc.date.min():%d %b} to {fc.date.max():%d %b %Y}. Data: CPCB via Kaggle (see README)."
)

with st.sidebar:
    cities = st.multiselect("Cities", config.CITIES, default=config.CITIES)
    horizon = st.slider("Forecast days", 1, config.FORECAST_DAYS, 7)
    lookback = st.slider("History to show (days)", 30, 365, 90)

tab_fc, tab_acc, tab_chat = st.tabs(["Forecast", "Model accuracy", "Ask PulseCast"])

with tab_fc:
    week = fc[fc.city.isin(cities)].groupby("city").head(horizon)
    ranking = week.groupby("city").yhat.mean().sort_values(ascending=False)
    cols = st.columns(max(len(ranking), 1))
    for col, (city, val) in zip(cols, ranking.items()):
        col.metric(city, f"{val:.0f} µg/m³", config.pm25_category(val), delta_color="off")

    start = daily.date.max() - pd.Timedelta(days=lookback)
    hist = daily[(daily.city.isin(cities)) & (daily.date >= start)]
    base = alt.Chart(hist).mark_line(strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)"),
        color=alt.Color("city:N", scale=color_scale, title=None),
        tooltip=["city", alt.Tooltip("date:T"), alt.Tooltip("pm25:Q", format=".0f")],
    )
    band = alt.Chart(week).mark_area(opacity=0.18).encode(
        x="date:T", y="yhat_lower:Q", y2="yhat_upper:Q", color=alt.Color("city:N", scale=color_scale, legend=None)
    )
    line = alt.Chart(week).mark_line(strokeWidth=2, strokeDash=[5, 3]).encode(
        x="date:T", y="yhat:Q", color=alt.Color("city:N", scale=color_scale, legend=None),
        tooltip=["city", alt.Tooltip("date:T"), alt.Tooltip("yhat:Q", title="forecast", format=".0f"),
                 alt.Tooltip("yhat_lower:Q", title="low", format=".0f"), alt.Tooltip("yhat_upper:Q", title="high", format=".0f"), "category"],
    )
    st.altair_chart((base + band + line).properties(height=380).interactive(), width="stretch")
    st.caption("Solid lines are measured values; dashed lines are the forecast with its 80% range shaded.")
    with st.expander("Forecast table"):
        st.dataframe(week[["city", "date", "yhat", "yhat_lower", "yhat_upper", "category"]], hide_index=True)

with tab_acc:
    st.subheader("How good is the forecast?")
    st.write(
        "Rolling-origin backtest: from 26 start dates across 2019, each model forecast the next 7 days "
        "using only earlier data. Errors are mean absolute error (MAE) in µg/m³; lower is better."
    )
    pivot = metrics.pivot(index="city", columns="model", values="mae").reindex(["ALL", *config.CITIES])
    st.dataframe(pivot.style.format("{:.1f}").highlight_min(axis=1, color="#d6ecff"), width="stretch")
    img = config.IMG_DIR / "backtest_mae.png"
    if img.exists():
        st.image(str(img))

with tab_chat:
    st.subheader("Ask PulseCast")
    st.caption('Try: "Which city is worst next week, and why?" or "How did Delhi in Nov 2019 compare with Nov 2018?"')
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
            answer = f"The agent isn't available: {type(exc).__name__}: {exc}. Check ANTHROPIC_API_KEY in .env."
        st.chat_message("assistant").write(answer)
        st.session_state.chat.append(("assistant", answer))
