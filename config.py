import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def database_uri():
    uri = os.getenv("DATABASE_URL") or "sqlite:///smartedu.db"
    scheme, separator, address = uri.partition("://")
    if separator and scheme in {"postgres", "postgresql"}:
        return f"postgresql+psycopg://{address}"
    if os.getenv("RENDER") == "true" and scheme != "postgresql+psycopg":
        raise RuntimeError("Set DATABASE_URL to the Render PostgreSQL connection URL.")
    return uri


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    SQLALCHEMY_DATABASE_URI = database_uri()
    DEVELOPMENT = os.getenv("SMARTEDU_ENV") == "development"
    SESSION_COOKIE_SECURE = not DEVELOPMENT
    REMEMBER_COOKIE_SECURE = not DEVELOPMENT
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_SAMESITE = "Lax"
    MAX_CONTENT_LENGTH = 256 * 1024
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI", "memory://")
    SUPPORT_THRESHOLD = 0.5
    EXTENSION_THRESHOLD = 0.8
    HOSTED_CLASS_ENROLLMENT = os.getenv("SMARTEDU_HOSTED_CLASS_ENROLLMENT") == "1"
