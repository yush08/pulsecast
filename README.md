# PulseCast

**Forecasting PM2.5 air pollution in 5 Indian cities, with an AI agent that answers questions about it.**

Ask *"Which city will have the worst air next week, and why?"* and PulseCast answers from its own
forecasts and data, not from guesswork: an LLM agent calls SQL and forecasting tools over a DuckDB
database, then explains the result in plain language.

![PulseCast dashboard on live data, with a forecast card per city and each day's chance of poor air](docs/img/dashboard.png)
*The dashboard on live OpenAQ data, 24 December 2026.*

![Last 60 days and the 30-day forecast](docs/img/forecast_30d.png)

## Why

Fine particulate matter (PM2.5) is India's biggest air-pollution health risk, and it is very seasonal:
Delhi's November average is about 5 times its July average. City agencies, schools and people with
asthma plan around it, so a forecast is useful only if two things hold: it beats a naive guess, and
someone can ask it a question without writing code.

## Results

Rolling-origin backtest: from 27 start dates across 2019 (every 2 weeks), each model forecast the next
7 days using only data from before that date. 945 real daily readings were scored; interpolated days
were skipped. Error is MAE in µg/m³ (lower is better).

| City | PulseCast | Prophet alone | Persistence | 7-day mean | Same day last week | PulseCast vs best baseline |
|---|---|---|---|---|---|---|
| **All cities** | **17.9** | 18.7 | 23.7 | 22.0 | 27.0 | **19% lower error** |
| Delhi | **30.6** | 31.4 | 41.9 | 43.7 | 51.8 | 27% lower |
| Lucknow | **24.5** | 25.2 | 37.4 | 28.5 | 39.3 | 14% lower |
| Chennai | **16.0** | 16.6 | 20.2 | 17.0 | 20.4 | 6% lower |
| Bengaluru | **8.9** | 9.3 | 10.0 | 10.4 | 12.0 | 11% lower |
| Hyderabad | 9.5 | 11.0 | **8.8** | 10.3 | 11.3 | 8% *higher* |

PulseCast is Prophet plus a correction: 70% of its miss on the latest reading is carried forward, fading by a quarter each day.
The settings were chosen on 2018 forecasts only, so 2019 is a fair test.

![Backtest error by city and model](docs/img/backtest_mae.png)

**What this shows**
- The model earns its keep where seasonality is strong: Delhi and Lucknow swing from ~40 to 200+ µg/m³
  between monsoon and winter, and a naive guess can't anticipate the turn. That's where PulseCast wins most.
- In Hyderabad, PM2.5 moves little from day to day, so "tomorrow = today" is very hard to beat and
  PulseCast still loses, though the correction cut the gap from 24% to 8%.
- The correction's gain is small (4%) and could still be chance (95% interval: -0.1 to 1.8 µg/m³), but it also showed up on live data.
  An earlier version that corrected by the whole of last week's error made Delhi worse (MAE 31.3 → 35.7). Carrying only part of the
  latest miss, and letting it fade, avoids that.

**Bad-air alerts.** PulseCast gives each of the next 7 days a chance of Poor-or-worse air (above 90 µg/m³) and shows an alert at 40% or more.
The simple rule below warns for the whole week whenever the latest reading was already Poor.

| Test | Poor days | PulseCast caught | Its alerts that came true | Simple rule caught | Its alerts that came true |
|---|---|---|---|---|---|
| 2019 | 207 of 945 | **82%** | 83% | 76% | **84%** |
| Live, Dec 2025 to Dec 2026 | 70 of 857 | **86%** | **68%** | 80% | 60% |

Alerts are strong in Delhi and weak elsewhere: in the live test only 6 of Lucknow's 24 alerts came true, and middling chances
(40 to 70%) came true just 22% of the time. In 2019 they were close to right (55%). The dashboard shows each city's record beside its alerts.

Full numbers: [`reports/backtest_metrics.csv`](reports/backtest_metrics.csv) and [`reports/alert_metrics.csv`](reports/alert_metrics.csv).

## What the data shows

![Monthly average PM2.5, 2015 to 2020](docs/img/trend_monthly.png)
![Average PM2.5 by month](docs/img/seasonality_by_month.png)

- North India (Delhi, Lucknow) peaks in **November** at ~220 to 240 µg/m³, about 8 times the CPCB
  "Good" limit; South Indian cities peak in December or January at 50 to 70.
- The 2020 lockdown (shaded) gave the cleanest April and May in the data: 35 µg/m³ across the 5 cities,
  against 60 to 74 in 2015 to 2019. The model treats it as a one-off event.

## How it works

```mermaid
flowchart LR
    A[CPCB daily CSV<br/>or OpenAQ API] -->|ingest.py| B[(DuckDB<br/>pm25_raw)]
    B -->|clean.py| C[(pm25_daily)]
    C -->|backtest.py| D[(backtest_metrics)]
    C -->|train.py: Prophet + correction| E[(forecasts)]
    C & D & E --> F[tools.py<br/>7 tools incl. read-only SQL]
    F <--> G[agent.py<br/>tool-use loop:<br/>Ollama or Claude]
    G --> H[Streamlit dashboard<br/>+ chat panel]
    E --> H
```

1. **Ingest and clean** (`ingest.py`, `clean.py`): load daily readings into DuckDB, build one row per
   city per day, drop impossible values, fill gaps of up to 3 days and flag them.
2. **Forecast** (`forecast.py`, `train.py`): Prophet on log(1+PM2.5) per city, with yearly and weekly
   seasonality plus Diwali and the 2020 lockdown as events, then the recent-level correction and the chance of Poor air. The 30-day forecast is stored in a table, so
   the app and the agent never wait for a model to fit.
3. **Backtest** (`backtest.py`): the rolling-origin test above, against three baselines.
4. **Agent** (`tools.py`, `agent.py`, `ollama.py`): the LLM, either a free local model through Ollama or
   Claude, gets seven tools: `rank_cities`, `get_forecast`, `get_alerts`,
   `explain_forecast`, `get_model_accuracy`, `list_cities` and `run_sql`. It decides which to call,
   we run them locally, and it writes the answer from the results. SQL runs on a read-only connection
   with file and network access turned off. If a local model states figures without calling a tool, the
   answer is sent back once and then withheld.
5. **Dashboard** (`app/streamlit_app.py`): bad-air alerts, forecast chart with 80% ranges, accuracy tables, chat panel.
6. **Evaluation** (`evals/agent_eval.py`): 9 questions whose answers are checked against the database,
   including an unsupported city and a request to delete data. The local `qwen3.5` model got 9 of 9 in its
   latest run ([`reports/agent_eval.csv`](reports/agent_eval.csv)).

A file-by-file walkthrough, with the reasoning behind each choice, is in
[docs/how_it_works.md](docs/how_it_works.md).

## Run it

Python 3.10+.

```bash
git clone https://github.com/yush08/pulsecast.git
cd pulsecast
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py          # builds data/pulsecast.duckdb, charts and forecasts (~2 minutes)
pytest -q                       # 38 tests, no API key or local model needed

streamlit run app/streamlit_app.py
```

### Set up the chat

The forecasts and dashboard work on their own. The chat needs one of these:

- **Ollama (default; free, no API key):** install [Ollama](https://ollama.com), run `ollama pull qwen3.5`
  (6.6 GB) and keep the app open. On a laptop with an 8 GB GPU, eval answers took from about 5 to 100 seconds, varying a lot between runs.
- **Claude (paid API):** copy `.env.example` to `.env`, set `LLM_PROVIDER=claude` and add your
  `ANTHROPIC_API_KEY`.

To use another Ollama model, set `OLLAMA_MODEL` in `.env`. It must support tool calling, and rerun the eval
before trusting it: with thinking turned off, `qwen3.5` skipped the tools and made up its numbers.

Ask the agent from the terminal:

```bash
python -m pulsecast.agent "Which city will have the worst air next week, and why?"
python evals/agent_eval.py      # runs the 9-question eval, writes reports/agent_eval.csv
```

## Data

Real CPCB station data, compiled in the Kaggle dataset "Air Quality Data in India (2015 - 2020)".
The repo ships a 5-city PM2.5 extract (250 KB). It ends on 1 Jul 2020, so the forecast covers July 2020.
See [data/DATA.md](data/DATA.md) for sources, gaps and limits.

### Use live data

The [OpenAQ](https://openaq.org) loader brings the forecast up to yesterday. It needs a free API key:

1. Get a key at [explore.openaq.org/register](https://explore.openaq.org/register).
2. Copy `.env.example` to `.env`, add the key as `OPENAQ_API_KEY` and set `PULSECAST_DATA=live`.
3. Run `python run_pipeline.py --refresh`, and again whenever you want newer readings.

Live results are kept in `data/live/`, so the figures above, which come from the 2015 to 2020 file, don't change.
On live data (24 December 2026), PulseCast's average error over the previous 12 months was 11.1 µg/m³, against 13.2 for the
best simple baseline (95% interval for the lead: 0.2 to 4.0 µg/m³). It still lost to the baseline in Hyderabad.
Winter is much harder: Delhi's average error is 41.0 from November to February and 11.0
the rest of the year, so the dashboard and the chat report the two separately. No city has readings from mid-October 2022 to mid-February 2025.

## Stack

Python · pandas · DuckDB (SQL) · Prophet · Ollama or Claude API (tool use) · Streamlit · Altair · Matplotlib · pytest

## Next steps

- Close the gap in Hyderabad. Switching it to a simple guess isn't justified yet: in 2018, the data used for choosing, PulseCast did better
  there (error 7.9, against 8.2 for the 7-day mean and 9.0 for persistence).
- Recheck the alert chances outside Delhi once there is a second full live winter.
- Add weather as a regressor (wind speed and boundary-layer height drive winter smog).
- Run the live-data refresh on a schedule.
