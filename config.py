"""Application settings loaded from environment variables."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY")
    DATABASE_PATH = PROJECT_ROOT / "database" / "breast_cancer.sqlite3"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    WTF_CSRF_ENABLED = True
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
