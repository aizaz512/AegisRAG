
from __future__ import annotations

import os
import sqlite3
import threading

from pathlib import Path

# Restrict checkpoint deserialization to safer built-in types.
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

from langgraph.checkpoint.sqlite import SqliteSaver


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

STORAGE_DIR = PROJECT_DIR / "storage"

DATABASE_PATH = STORAGE_DIR / "graph_checkpoints.sqlite"


# ============================================================
# SHARED DATABASE RESOURCES
# ============================================================

_connection: sqlite3.Connection | None = None

_checkpointer: SqliteSaver | None = None

_initialization_lock = threading.RLock()


# ============================================================
# INITIALIZATION
# ============================================================

def initialize_checkpointer() -> SqliteSaver:
    """
    Initialize the persistent SQLite checkpoint database.

    A single connection and checkpointer are reused throughout
    the application lifecycle.

    SQLite is intended here for a lightweight, single-process
    deployment.
    """

    global _connection, _checkpointer

    with _initialization_lock:

        if _checkpointer is not None:
            return _checkpointer

        STORAGE_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        connection = None

        try:
            connection = sqlite3.connect(
                str(DATABASE_PATH),
                check_same_thread=False,
                timeout=30,
            )

            connection.execute(
                "PRAGMA journal_mode=WAL"
            )

            connection.execute(
                "PRAGMA busy_timeout=30000"
            )

            saver = SqliteSaver(connection)

            _connection = connection
            _checkpointer = saver

            return saver

        except Exception:
            if connection is not None:
                connection.close()

            raise


# ============================================================
# CHECKPOINTER ACCESS
# ============================================================

def get_checkpointer() -> SqliteSaver:
    """
    Return the shared LangGraph SQLite checkpointer.

    Initializes it automatically when required.
    """

    return initialize_checkpointer()


# ============================================================
# DATABASE INFORMATION
# ============================================================

def get_database_path() -> Path:
    """Return the absolute SQLite database location."""

    return DATABASE_PATH


def is_checkpointer_initialized() -> bool:
    """Check whether the shared checkpointer is initialized."""

    with _initialization_lock:
        return _checkpointer is not None


# ============================================================
# CLEAN SHUTDOWN
# ============================================================

def close_checkpointer() -> None:
    """
    Close the shared SQLite connection safely.

    Call during FastAPI application shutdown.
    """
    global _connection, _checkpointer

    with _initialization_lock:
        if _connection is not None:
            _connection.close()

        _connection = None
        _checkpointer = None
