from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

from app.config import settings

os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

PROJECT_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = PROJECT_DIR / "storage"
DATABASE_PATH = STORAGE_DIR / "graph_checkpoints.sqlite"

_connection: Any | None = None
_pool: Any | None = None
_checkpointer: Any | None = None
_initialization_lock = threading.RLock()
_backend = "uninitialized"


def initialize_checkpointer() -> Any:
    """Use PostgreSQL with a connection pool in production; SQLite locally."""
    global _connection, _pool, _checkpointer, _backend

    with _initialization_lock:
        if _checkpointer is not None:
            return _checkpointer

        if settings.database_url.strip():
            if settings.database_sslmode not in {"require", "verify-ca", "verify-full"}:
                raise RuntimeError("DATABASE_URL must include a valid TLS sslmode.")

            pool = None
            try:
                from langgraph.checkpoint.postgres import PostgresSaver
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool

                pool = ConnectionPool(
                    conninfo=settings.database_url,
                    min_size=1,
                    max_size=5,
                    timeout=15,
                    kwargs={
                        "autocommit": True,
                        "prepare_threshold": 0,
                        "row_factory": dict_row,
                    },
                    open=False,
                )
                pool.open(wait=True, timeout=15)
                saver = PostgresSaver(pool)
                saver.setup()

                # Checkpoints are private server-side state, never exposed through Data API roles.
                with pool.connection() as connection:
                    for table in (
                        "checkpoints",
                        "checkpoint_blobs",
                        "checkpoint_writes",
                        "checkpoint_migrations",
                    ):
                        connection.execute(
                            f'REVOKE ALL PRIVILEGES ON TABLE public."{table}" FROM anon, authenticated'
                        )

                _pool = pool
                _checkpointer = saver
                _backend = "postgres"
                return saver

            except Exception:
                if pool is not None:
                    pool.close()
                raise

        if settings.environment.casefold() == "production":
            raise RuntimeError(
                "DATABASE_URL is required in production; SQLite is development-only."
            )

        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(DATABASE_PATH),
            check_same_thread=False,
            timeout=30,
        )
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=30000")

        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(connection)
        _connection = connection
        _checkpointer = saver
        _backend = "sqlite"
        return saver


def get_checkpointer() -> Any:
    return initialize_checkpointer()


def get_database_path() -> Path:
    return DATABASE_PATH


def is_checkpointer_initialized() -> bool:
    with _initialization_lock:
        return _checkpointer is not None


def get_checkpointer_backend() -> str:
    with _initialization_lock:
        return _backend


def check_database_connection() -> bool:
    with _initialization_lock:
        if _pool is not None:
            try:
                with _pool.connection() as connection:
                    row = connection.execute("SELECT 1 AS ready").fetchone()
                    return bool(row and row["ready"] == 1)
            except Exception:
                return False
        if _connection is not None:
            try:
                _connection.execute("SELECT 1")
                return True
            except sqlite3.Error:
                return False
        return False


def close_checkpointer() -> None:
    global _connection, _pool, _checkpointer, _backend
    with _initialization_lock:
        if _pool is not None:
            _pool.close()
        if _connection is not None:
            _connection.close()
        _connection = None
        _pool = None
        _checkpointer = None
        _backend = "uninitialized"
