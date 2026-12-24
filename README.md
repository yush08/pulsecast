# PulseCast

**Forecasting PM2.5 air pollution in 5 Indian cities, with an AI agent that answers questions about it.**

Ask *"Which city will have the worst air next week, and why?"* and PulseCast answers from its own
forecasts and data, not from guesswork: an LLM agent calls SQL and forecasting tools over a DuckDB
database, then explains the result in plain language.

![Last 60 days and the 30-day forecast](docs/img/forecast_30d.png)

## Why

Fine particulate matter (PM2.5) is India's biggest air-pollution health risk, and it is very seasonal:
Delhi's November average is about 5 times its July average. City agencies, schools and people with
asthma plan around it, so a forecast is useful only if two things hold: it beats a naive guess, and
someone can ask it a question without writing code.

## Results

Rolling-origin backtest: from 26 start dates across 2019 (every 2 weeks), each model forecast the next
7 days using only data from before that date. 945 real daily readings were scored; interpolated days
were skipped. Error is MAE in µg/m³ (lower is better).

| City | Prophet (PulseCast) | Persistence | 7-day mean | Same day last week | Prophet vs best baseline |
|---|---|---|---|---|---|
| **All cities** | **18.6** | 23.7 | 22.0 | 27.0 | **15% lower error** |
| Delhi | **31.3** | 41.9 | 43.7 | 51.8 | 25% lower |
| Lucknow | **25.1** | 37.4 | 28.5 | 39.3 | 12% lower |
| Chennai | **16.7** | 20.2 | 17.0 | 20.4 | 2% lower |
| Bengaluru | **9.2** | 10.0 | 10.4 | 12.0 | 7% lower |
| Hyderabad | 10.9 | **8.8** | 10.3 | 11.3 | 23% *higher* |

![Backtest error by city and model](docs/img/backtest_mae.png)

**What this shows**
- The model earns its keep where seasonality is strong: Delhi and Lucknow swing from ~40 to 200+ µg/m³
  between monsoon and winter, and a naive guess can't anticipate the turn. That's where Prophet wins most.
- In Hyderabad, PM2.5 moves little from day to day, so "tomorrow = today" is very hard to beat and
  Prophet's seasonal average loses. A production version would pick the model per city from the backtest.
- Tried and dropped: correcting Prophet by last week's error. It helped Chennai slightly but made Delhi
  worse (MAE 31.3 → 35.7), so it isn't in the final model.

Full numbers (RMSE, MAPE): [`reports/backtest_metrics.csv`](reports/backtest_metrics.csv).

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
    C -->|train.py: Prophet| E[(forecasts)]
    C & D & E --> F[tools.py<br/>6 tools incl. read-only SQL]
    F <--> G[agent.py<br/>Claude tool-use loop]
    G --> H[Streamlit dashboard<br/>+ chat panel]
    E --> H
```

1. **Ingest and clean** (`ingest.py`, `clean.py`): load daily readings into DuckDB, build one row per
   city per day, drop impossible values, fill gaps of up to 3 days and flag them.
2. **Forecast** (`forecast.py`, `train.py`): Prophet on log(1+PM2.5) per city, with yearly and weekly
   seasonality plus Diwali and the 2020 lockdown as events. The 30-day forecast is stored in a table, so
   the app and the agent never wait for a model to fit.
3. **Backtest** (`backtest.py`): the rolling-origin test above, against three baselines.
4. **Agent** (`tools.py`, `agent.py`): Claude gets six tools: `rank_cities`, `get_forecast`,
   `explain_forecast`, `get_model_accuracy`, `list_cities` and `run_sql`. It decides which to call,
   we run them locally, and it writes the answer from the results. SQL runs on a read-only connection
   with file and network access turned off.
5. **Dashboard** (`app/streamlit_app.py`): forecast chart with 80% ranges, accuracy table, chat panel.
6. **Evaluation** (`evals/agent_eval.py`): 8 questions whose answers are checked against the database,
   including an unsupported city and a request to delete data.

A file-by-file walkthrough, with the reasoning behind each choice, is in
[docs/how_it_works.md](docs/how_it_works.md).

## Run it

Python 3.10+.

```bash
git clone https://github.com/yush08/pulsecast.git
cd pulsecast
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py          # builds data/pulsecast.duckdb, charts and forecasts (~1 minute)
pytest -q                       # 11 tests, no API key needed

cp .env.example .env            # Windows: copy .env.example .env, then add your Claude API key
streamlit run app/streamlit_app.py
```

Ask the agent from the terminal:

```bash
python -m pulsecast.agent "Which city will have the worst air next week, and why?"
python evals/agent_eval.py      # runs the 8-question eval, writes reports/agent_eval.csv
```

The forecasts and dashboard work without a key; only the chat needs one.

## Data

Real CPCB station data, compiled in the Kaggle dataset "Air Quality Data in India (2015 - 2020)".
The repo ships a 5-city PM2.5 extract (250 KB). It ends on 1 Jul 2020, so the forecast covers July 2020.
For current data, `python -m pulsecast.openaq` pulls the last 2 years from the OpenAQ API (free key);
see [data/DATA.md](data/DATA.md) for sources, gaps and limits.

## Stack

Python · pandas · DuckDB (SQL) · Prophet · Claude API (tool use) · Streamlit · Altair · Matplotlib · pytest

## Next steps

- Pick the model per city from the backtest (persistence for Hyderabad).
- Add weather as a regressor (wind speed and boundary-layer height drive winter smog).
- Run the OpenAQ loader on a schedule and refresh the forecast daily.
