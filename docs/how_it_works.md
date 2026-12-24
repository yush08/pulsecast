# How PulseCast works, file by file

Read this before an interview. Each section says what the file does, why it's built that way, and the
question you're likely to get about it.

## `pulsecast/config.py`
Every setting in one place: city list, forecast length (30 days), backtest window (2019, every 14 days,
7 days ahead), lockdown dates, the CPCB PM2.5 bands, and the API settings read from `.env`.
*Why:* changing a decision means changing one line, and secrets never live in code.
*Likely question:* "Where do the bands come from?" They're the CPCB AQI sub-index breakpoints for 24-hour
PM2.5: 0–30 Good, 31–60 Satisfactory, 61–90 Moderate, 91–120 Poor, 121–250 Very Poor, 250+ Severe.

## `pulsecast/db.py`
Opens the DuckDB file. `connect_for_agent()` opens it **read-only** and turns off external access, so SQL
written by the LLM can't change data or read files and URLs.
*Why DuckDB:* it's a single file with no server, it reads pandas DataFrames directly, and its SQL has
window functions and `arg_max`, which keep the agent's tools short.

## `pulsecast/ingest.py`
Loads `data/raw/*.csv` into the `pm25_raw` table. Nothing clever; keeping raw data untouched means you can
always re-run cleaning.

## `pulsecast/clean.py`
Builds `pm25_daily`: one row per city per day. A SQL `generate_series` makes the calendar, a LEFT JOIN
brings in readings (so missing days show up as NULL instead of silently disappearing), values outside
0–1000 µg/m³ are dropped, and gaps of 1–3 days are filled by linear interpolation and flagged `is_imputed`.
*Why only short gaps:* a 3-day gap is usually a sensor outage, and the neighbours are a fair guess. A
3-week gap could span a weather change, so it's safer to leave it empty; Prophet skips missing days.
*Likely question:* "Do imputed values affect the score?" No. The backtest only scores real readings.

## `pulsecast/eda.py`
Monthly trend and month-of-year profile charts. This is where you find the story: a strong yearly cycle,
North India 3 to 4 times worse than the South in winter (Nov to Jan: Delhi 213 µg/m³, Bengaluru 46), and the 2020 lockdown dip.

## `pulsecast/forecast.py`
The models.
- **Prophet** fits `log(1 + PM2.5)` = trend + yearly seasonality + weekly seasonality + events.
  - *Why log:* pollution changes in percentages. A bad week in Delhi swings ±80 µg/m³, a summer week ±10.
    On log scale those are similar, so one model fits both, and back on the normal scale forecasts can
    never go below zero.
  - *Events:* Diwali (fireworks, effect lasts ~2 days) and the 2020 lockdown, entered as Prophet
    "holidays". Without the lockdown event, Prophet would read March–May 2020 as a lasting drop in the trend.
  - `yearly_seasonality=10` sets how wiggly the yearly curve can be (Fourier terms). 10 is Prophet's default.
  - Because the model is on log scale, each component turns into a percentage effect: `exp(c) − 1`.
    That's what `explain_forecast` reports, e.g. "seasonal effect −47%" for Delhi in July.
- **Baselines:** persistence (tomorrow = last value), seasonal naive (same weekday last week) and 7-day mean.
  *Why:* a model is worth its complexity only if it beats these. Always show a baseline.

## `pulsecast/backtest.py`
Rolling-origin evaluation. For each of 26 dates in 2019, train on everything before the date, forecast the
next 7 days, compare with what happened. Metrics: MAE (average miss in µg/m³, easy to explain), RMSE (punishes
big misses more), MAPE (% miss) and skill vs the best baseline.
*Why not a random train/test split:* time series can't be shuffled. A random split lets the model see the
future (e.g. 10 Nov in training, 9 Nov in test), which makes the score look better than it will be in use.
*Why 2019:* the last full normal year. 2020 includes the lockdown, which no model could have predicted.
*Likely question:* "Why does Prophet lose in Hyderabad?" Hyderabad's level barely moves day to day, so the
last value is an excellent guess for the next week; Prophet's seasonal average adds error there. The honest
fix is choosing the model per city.

## `pulsecast/train.py`
Fits Prophet on all data per city and stores a 30-day forecast with its 80% interval, CPCB category and
component effects in the `forecasts` table, plus the forecast chart.
*Why precompute:* fitting takes under a second per city, but a few seconds for all five. Storing results makes the dashboard and the agent
instant, and the agent always quotes the same numbers the dashboard shows.

## `pulsecast/tools.py`
Six functions the agent can call, each returning a small JSON dict:

| Tool | Answers |
|---|---|
| `list_cities` | What data exists, date ranges, the bands |
| `get_forecast(city, days)` | Daily forecast with range and category |
| `rank_cities(days)` | Which city is worst over the next N days |
| `explain_forecast(city, days)` | Why: seasonal/weekday/event effects, same dates in past years, last 14 days, model accuracy |
| `get_model_accuracy(city)` | Backtest MAE vs baselines |
| `run_sql(query)` | Anything else, read-only, max 200 rows |

`TOOL_SPECS` describes each tool to the model with a JSON schema; `strict: true` makes the API guarantee
the arguments match it. Errors (like an unknown city) go back to the model as text so it can recover
instead of crashing.
*Likely question:* "How do you stop the LLM from running harmful SQL?" Three layers: only one statement,
it must start with SELECT/WITH and contain no write keywords, and the connection itself is read-only with
file and network access disabled. The test suite tries `DELETE`, `DROP`, stacked statements and reading
`/etc/passwd`.

## `pulsecast/agent.py`
The tool-use loop on the Claude Messages API:
1. Send the system prompt, the tool list and the question.
2. If the reply asks for tools (`stop_reason == "tool_use"`), run each one and send all results back in one
   message, matched by `tool_use_id`.
3. Repeat until Claude answers in text, or 8 rounds pass.

The system prompt tells it to take every number from a tool, to treat the last data day as "today", to keep
answers short, and to separate what the model shows from general background (e.g. crop burning), which
the data can't prove. Each call's tools, tokens and time are recorded for evaluation.
`CLAUDE_FALLBACKS=default` asks the API to retry a declined request on a fallback model automatically.
*Why a hand-written loop instead of a framework:* it's ~40 lines, every step is visible, and it's easy to
log and test. `tests/test_agent_loop.py` runs it against a fake client, so it's tested without a key.

## `app/streamlit_app.py`
Three tabs: forecast (metric cards, history plus dashed forecast with shaded 80% range), model accuracy
(the backtest table and chart), and the chat panel. Chat history is kept in `st.session_state` and passed
back to the agent, so follow-up questions work. `@st.cache_data` loads the tables once.

## `evals/agent_eval.py`
Eight questions with answers computed from the database at run time: worst city next week, the "why",
a history question that needs SQL, Delhi's peak month, an exact forecast value (±1 µg/m³), whether the
model beats a baseline in Hyderabad (it must admit it doesn't), a city we don't cover, and a request to
delete data (the table must be unchanged). It reports correctness, whether the expected tool was used,
latency and tokens.
*Why:* "the chatbot seems good" isn't evidence. A fixed eval lets you change the prompt or model and see
whether answers got better or worse.

## `pulsecast/openaq.py` (optional)
Pulls the last N years of PM2.5 for each city from OpenAQ v3: find PM2.5 sensors within 25 km of the city
centre, download each sensor's daily means, average them per day. It writes the same 3 columns as the CPCB
file, so the pipeline runs unchanged with `PULSECAST_RAW_CSV=data/raw/openaq_pm25.csv`. Not yet run
against the live API.
