"""Run every data step in order: ingest -> clean -> charts -> backtest -> final forecast.

    python run_pipeline.py              # full run (about a minute)
    python run_pipeline.py --skip-backtest
"""
import argparse

from pulsecast import backtest, clean, eda, ingest, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-backtest", action="store_true")
    args = ap.parse_args()
    ingest.run()
    clean.run()
    eda.run()
    if not args.skip_backtest:
        backtest.run()
    train.run()
    print("Done. Start the dashboard with:  streamlit run app/streamlit_app.py")
