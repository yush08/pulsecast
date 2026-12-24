import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pulsecast import config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def require_db():
    if not config.DB_PATH.exists():
        pytest.skip("Run `python run_pipeline.py` first to build the database.")
