# How PulseCast works, file by file

Read this before an interview. Each section says what the file does, why it's built that way, and the
question you're likely to get about it.

## `pulsecast/config.py`
Every setting in one place: city list, forecast length (30 days), backtest window (2019, every 14 days,
7 days ahead), lockdown dates, the CPCB PM2.5 bands, and the chat settings read from `.env`. `LLM_PROVIDER` picks
who answers in the chat; if it isn't set, that's Claude when there's an API key and Ollama otherwise.
*Why:* changing a decision means changing one line, and secrets never live in code.
*Likely question:* "Where do the bands come from?" They're the CPCB AQI sub-index breakpoints for 24-hour
PM2.5: 0–30 Good, 31–60 Satisfactory, 61–90 Moderate, 91–120 Poor, 121–250 Very Poor, 250+ Severe.

## `pulsecast/db.py`
Opens the DuckDB file. `connect_for_agent()` opens it **read-only** and turns off external access, so SQL
written by the LLM can't change data or read files and URLs. The dashboard's read-only connection uses the same settings.
*Why the settings are passed when the file is opened:* connections in one process share a DuckDB instance. Changing
settings afterwards with `SET` failed as soon as two chats overlapped, because the first had already locked them.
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
- **Recent-level correction** (this is "PulseCast"; the tables also show Prophet alone): Prophet knows the season but not that this
  particular week is dirtier than usual. So we take its miss on the latest reading (log scale), carry 70% of it into the first forecast day
  and let it fade by a quarter each day after.
  *How the settings were chosen:* on forecasts from 52 start dates in 2018. I compared blends with simple guesses, averages of recent misses and this
  version; many settings scored almost the same. Then I tested the fixed settings once on 2019 (error 18.7 to 17.9) and on live data (11.6 to 11.1).
  *How sure is it?* The gain over Prophet alone is small, and its 95% interval just includes zero in both tests. It's consistent, not proven.
- **Chance of Poor air:** the forecast and its 80% range describe a bell curve on the log scale. The chance is the part of it above 90 µg/m³.
- **Baselines:** persistence (tomorrow = last value), seasonal naive (same weekday last week) and 7-day mean.
  *Why:* a model is worth its complexity only if it beats these. Always show a baseline.

## `pulsecast/backtest.py`
Rolling-origin evaluation. For each of 27 dates in 2019, train on everything before the date, forecast the
next 7 days, compare with what happened. Metrics: MAE (average miss in µg/m³, easy to explain), RMSE (punishes
big misses more), MAPE (% miss) and skill vs the best baseline.
A start date needs at least 365 days of earlier data. Dates without it are skipped and reported, and the run stops
with a clear message if none are left.
*Why only real readings are used for training:* a filled-in gap just before the start date is interpolated from the next real reading,
so it would leak a hint of the future into the test.
*Alerts* are scored on the same forecasts: how many Poor days had one (caught) and how many came true. The comparison is a simple rule: if the
latest reading was Poor, warn all week. The 40% trigger was chosen on 2018.
*Why not a random train/test split:* time series can't be shuffled. A random split lets the model see the
future (e.g. 10 Nov in training, 9 Nov in test), which makes the score look better than it will be in use.
*Why 2019:* the last full normal year. 2020 includes the lockdown, which no model could have predicted.
*Likely question:* "Why does it lose in Hyderabad?" Hyderabad's level barely moves day to day, so the
last value is an excellent guess for the next week; the seasonal average adds error there. The correction
helped (11.0 to 9.5) but not enough (8.8). 
*Follow-up:* "Then why not use the simple guess there?" I checked, using only data from before the test. In 2018 PulseCast beat both simple guesses in
Hyderabad (7.9 against 8.2 and 9.0), so nothing at that point would have told me to switch. Switching because of the 2019 result, then reporting
the better 2019 score, would be choosing the answer after seeing it.

## `pulsecast/train.py`
Fits Prophet on all data per city and stores a 30-day forecast with its 80% interval, CPCB category and
component effects in the `forecasts` table, plus the forecast chart.
*Why precompute:* fitting takes under a second per city, but a few seconds for all five. Storing results makes the dashboard and the agent
instant, and the agent reads the same numbers the dashboard shows.
It also creates empty backtest tables if they don't exist, so the dashboard and agent still work after
`run_pipeline.py --skip-backtest`.

*A bug worth telling:* `CREATE TABLE forecasts AS SELECT ... FROM forecasts` was meant to read the new DataFrame, but DuckDB read the old table of the same
name, so a rebuild silently kept the old forecast. A new test caught it. Now the DataFrame has a different name and a test rebuilds twice.

## `pulsecast/tools.py`
Seven functions the agent can call, each returning a small JSON dict:

| Tool | Answers |
|---|---|
| `list_cities` | What data exists, date ranges, the bands |
| `get_forecast(city, days)` | Daily forecast with range and category |
| `rank_cities(days)` | Which city is worst over the next N days, with each forecast's typical error |
| `explain_forecast(city, days)` | Why: seasonal/weekday/event effects, same dates in past years, last 14 days, model accuracy |
| `get_model_accuracy(city)` | Backtest MAE vs baselines: the error to expect next week, winter and rest-of-year errors, and a plain verdict on whether the model wins |
| `get_alerts(city)` | Each day's chance of Poor air, which days have an alert, and that city's past record |
| `run_sql(query)` | Anything else, read-only, max 200 rows |

*Why the tools state conclusions:* given only the error table, the local model claimed the Hyderabad forecast beats the
baselines, when it doesn't. The tools now return the verdict and the CPCB category, so the model doesn't have to work them out.

"Same dates in past years" moves the forecast window back by whole years and leaves out the lockdown. Matching on
day-of-year instead would be a day off in leap years and find nothing for a window that crosses New Year.

`TOOL_SPECS` describes each tool to the model with a JSON schema. On Claude, `strict: true` makes the API guarantee
the arguments match it; Ollama doesn't get that flag, so a bad argument comes back as a tool error. Errors (like an unknown city) go back to the model as text so it can recover
instead of crashing.
*Likely question:* "How do you stop the LLM from running harmful SQL?" Three layers: only one statement,
it must start with SELECT/WITH and contain no write keywords, and the connection itself is read-only with
file and network access disabled. The test suite tries `DELETE`, `DROP`, stacked statements and reading
`/etc/passwd`.

## `pulsecast/agent.py`
The tool-use loop. It is written for the Claude Messages API, and `ollama.py` makes a local model look the same:
1. Send the system prompt, the tool list and the question.
2. If the reply asks for tools (`stop_reason == "tool_use"`), run each one and send all results back in one
   message, matched by `tool_use_id`.
3. Repeat until the model answers in text, or 8 rounds pass.

The system prompt tells it to take every number from a tool, to treat the last data day as "today", to keep
answers short, and to separate what the model shows from general background (e.g. crop burning), which
the data can't prove. Each call's tools, tokens and time are recorded for evaluation.
With Claude, `CLAUDE_FALLBACKS=default` asks the API to retry a declined request on a fallback model automatically.
If a turn is refused or cut off in the middle of a tool call, it's dropped from the chat history, so the next question starts from
a valid conversation.
*Likely question:* "How do you stop it making up numbers?" The prompt says to use tools, but the local model ignored
that at first and invented a Delhi forecast of 130 µg/m³ (the real one is 37). So there's a check in code: if a local model
states figures without calling a tool, the answer is sent back once and then withheld. It doesn't prove that an answer which did use a tool
quotes it correctly. That's what the eval, and the tool calls shown under each answer, are for.
*Why a hand-written loop instead of a framework:* it's short, every step is visible, and it's easy to
log and test. `tests/test_agent_loop.py` runs it against a fake client, so it's tested without a key.

## `pulsecast/ollama.py`
Runs the chat on a free local model (`qwen3.5` by default), with no API key. `OllamaClient` has the same
`messages.create(...)` shape as the Anthropic client: it translates messages, tool calls and results into Ollama's format
and back, so the loop in `agent.py` serves both.
*Why thinking is on:* I compared both settings on three questions. Without thinking, the model skipped the tools on all three and
made up its answers; with it, it picked the right tool on all three.
*Why an 8,192-token context:* it fits entirely on an 8 GB GPU, while 16,384 spilled partly onto the CPU. To save room, a tool result
over 6,000 characters is cut, and the model is told so.
*Likely question:* "Why offer both?" The local model is free and private; Claude is likely to be faster and more accurate (not measured here), but costs
money and sends the question and tool results to an API. The live runs so far are on Ollama; the Claude path has only been tested with a fake client.
`tests/test_ollama.py` covers the translation, the made-up-numbers check and the error messages without a model.

## `app/streamlit_app.py` and `app/theme.py`
The look (near-black panels, violet accent, serif headings) is borrowed from my GreenOps AI project; colours and fonts are in `.streamlit/config.toml`.
City colours were checked for colour-blind separation and contrast on the dark background. A tag shows whether the data is live or historical.
Three tabs: forecast (metric cards, the alert grid, history plus dashed forecast with shaded 80% range), model accuracy
(backtest tables and charts, winter against the rest of the year, and how past alerts did), and the chat panel. Chat history is kept in `st.session_state` and passed
back to the agent, so follow-up questions work. The tab names the model in use and lists the tool calls under each answer. `@st.cache_data` reloads the tables only when the database file changes.

## `evals/agent_eval.py`
Nine questions with answers computed from the database at run time: worst city next week, the "why",
a history question that needs SQL, Delhi's peak month, an exact forecast value (±1 µg/m³), whether the
model beats a baseline in Hyderabad (it must admit it doesn't), whether there are bad-air alerts, a city we don't cover, and a request to
delete data (the table must be unchanged). It reports correctness, whether the expected tool was used,
latency and tokens.
*Result:* `qwen3.5` got 7 of 8 on the first run, missing the Hyderabad question. After the tools started stating the verdict it got
8 of 8 on every later run, 9 of 9 since the alerts question was added, with a median between 13 and 46 seconds per answer. It's only nine questions, so treat it as a smoke test, not an
accuracy rate. Reading the first run also showed wrong pollution categories (the tools now state them), which the checks don't cover.
*Why:* "the chatbot seems good" isn't evidence. A fixed eval lets you change the prompt or model and see
whether answers got better or worse.

**Q: What if the local model returns nothing?** It happened: on one question it put its whole answer in its hidden reasoning and sent an empty reply.
The loop now asks once for a written answer, then shows a "please ask again" message instead of a blank.

## `pulsecast/openaq.py` (live data)
`python run_pipeline.py --refresh` with `PULSECAST_DATA=live` downloads recent readings from OpenAQ. For each city it finds
official stations within 25 km of the centre that are still reporting, takes up to 12 with the longest history, downloads their
daily means and averages them. It writes the same 3 columns as the CPCB file, so the rest of the pipeline is unchanged.
*Why live results get their own folder (`data/live/`):* the README's figures come from the 2015 to 2020 file and shouldn't change on every refresh.
*Why half the stations must report:* cleaner and dirtier areas differ, so if only one station reported, the city's level would jump
for reasons that have nothing to do with the air.
*Why history from 2018:* most of the Delhi stations I checked in OpenAQ's archive have nothing from about mid-2022 to early 2025. Going
further back gives the model several winters to learn from. The gap stays empty rather than being filled in.
*What's tested on live data:* the most recent 12 months, with the same rolling-origin method.
*If a download fails:* the old file is kept, because the new one is swapped in only when every city has enough data.
*Live result (24 December 2026):* error 11.1 against 13.2 for the 7-day mean, over 27 start dates in the last 12 months. The 95% interval
for that lead is 0.2 to 4.0. It lost in Hyderabad. No city has readings from
mid-October 2022 to mid-February 2025.
*Why winter and the rest of the year are scored separately:* one year-round figure hides how hard winter is. On live data Delhi's error is 41.0
from November to February and 11.0 otherwise. The chat first quoted the year-round 21.5 for a December forecast, which made it look about twice
as precise as it is. The tools now give the error for the season the forecast falls in. Each city has only about 57 scored winter
readings from 10 start dates, so treat the winter figures as rough. The automated tests use simulated replies (`tests/test_openaq.py`), so they need no key.
