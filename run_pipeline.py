"""Run every data step in order: ingest -> clean -> charts -> backtest -> final forecast.

    python run_pipeline.py              # full run (about a minute)
    python run_pipeline.py --skip-backtest
    python run_pipeline.py --refresh    # download live data first (needs PULSECAST_DATA=live, see .env.example)
"""
import argparse

from pulsecast import backtest, clean, config, eda, ingest, openaq, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="download the latest OpenAQ readings first")
    args = ap.parse_args()
    if args.refresh:
        if not config.LIVE:
            ap.error("--refresh needs PULSECAST_DATA=live in .env")
        openaq.run()
    ingest.run()
    clean.run()
    eda.run()
    if not args.skip_backtest:
        backtest.run()
    train.run()
    print("Done. Start the dashboard with:  streamlit run app/streamlit_app.py")
