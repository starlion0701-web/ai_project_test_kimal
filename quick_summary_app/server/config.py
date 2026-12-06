import os
from pathlib import Path
from dotenv import load_dotenv

_BASE = Path(__file__).resolve().parent
load_dotenv(_BASE / ".env")
load_dotenv(_BASE.parent.parent / "server" / ".env")

APP_NAME = "QuickNote AI API"
APP_VERSION = "1.0.0"
PORT = int(os.getenv("PORT", "8080"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite").strip()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

GAS_CORS_ORIGINS = [
    "https://script.google.com",
    "https://script.googleusercontent.com",
    "http://localhost:3000",
    "http://localhost:8080",
]
