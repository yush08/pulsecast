# Data

## What's in `data/raw/cpcb_city_day_pm25_5cities.csv`

Daily mean PM2.5 (µg/m³) for Delhi, Lucknow, Chennai, Hyderabad and Bengaluru,
1 Jan 2015 to 1 Jul 2020: 10,042 rows, columns `city, date, pm25`.

- **Original source:** Central Pollution Control Board (CPCB), India, official
  continuous monitoring stations, averaged per city per day.
- **Compiled by:** the Kaggle dataset "Air Quality Data in India (2015 - 2020)"
  by Vijay Rohan (vopani), file `city_day.csv`. This repo keeps only the PM2.5
  column for 5 cities. Check the Kaggle page for the dataset's licence before
  reusing it elsewhere.
- **Why these 5 cities:** they have the most complete PM2.5 records in the file
  (1,860 to 2,000 days each), and they span the range from India's worst air
  (Delhi, Lucknow) to some of its cleanest big cities (Bengaluru).

## Known limits

- The data stops on 1 Jul 2020, so "next week" in the app means early July 2020.
  For current data, set `PULSECAST_DATA=live` and run `python run_pipeline.py --refresh` (see the README).
- City values are averages of whichever stations reported that day, so a change
  in station count can shift the average a little.
- 95 to 130 days per city have no reading (none for Delhi). Gaps of up to 3 days
  are interpolated and flagged `is_imputed`; longer gaps stay empty.
- Mar to May 2020 is the national lockdown, far cleaner than normal. The model
  treats it as a one-off event and the backtest scores 2019 only.

## Tables the pipeline creates (`data/pulsecast.duckdb`)

| Table | What it holds |
|---|---|
| `pm25_raw` | the CSV as loaded |
| `pm25_daily` | one row per city per day, cleaned, with `is_imputed` |
| `backtest_predictions` | every backtest forecast next to the real value |
| `backtest_metrics` | MAE, RMSE, MAPE per city and model |
| `forecasts` | the 30-day forecast per city, with seasonal, weekday and event effects |
