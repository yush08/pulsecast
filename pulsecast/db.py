"""Small helpers for opening the DuckDB file."""
from __future__ import annotations

import duckdb

from . import config


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(config.DB_PATH), read_only=read_only)


def connect_for_agent() -> duckdb.DuckDBPyConnection:
    """A locked-down connection for SQL that the LLM writes.

    read_only blocks INSERT/UPDATE/DROP, and turning off external access stops a
    query from reading files or URLs outside the database.
    """
    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con
