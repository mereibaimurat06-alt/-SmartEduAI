import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", "sqlite:///smartedu.db")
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
