"""SQLite connection and schema helpers for the Flask application."""

import sqlite3

from flask import current_app, g


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    input_data TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    class_probabilities TEXT NOT NULL,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    batch_id TEXT,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_predictions_user_created
ON predictions (user_id, created_at DESC);
"""


def get_db() -> sqlite3.Connection:
    """Return a request-scoped SQLite connection with foreign keys enabled."""
    if "db" not in g:
        database_path = current_app.config["DATABASE_PATH"]
        database_path.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(database_path)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_error=None) -> None:
    """Close the request-scoped connection when the Flask context ends."""
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()


def init_db() -> None:
    """Create the user and prediction tables if they do not exist."""
    connection = get_db()
    connection.executescript(SCHEMA)
    prediction_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(predictions)")
    }
    if "batch_id" not in prediction_columns:
        connection.execute("ALTER TABLE predictions ADD COLUMN batch_id TEXT")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_predictions_user_batch ON predictions (user_id, batch_id)"
    )
    connection.commit()


def init_app(app) -> None:
    """Register database cleanup and initialize the schema for this app."""
    app.teardown_appcontext(close_db)
    with app.app_context():
        init_db()
