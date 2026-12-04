import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from /server or workspace root if present
_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env")
load_dotenv(_BASE_DIR.parent / ".env")

APP_NAME = "LearnFlow AI API"
APP_VERSION = "1.1.0"

PORT = int(os.getenv("PORT", "8080"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()

ADMIN_EMAILS: set[str] = {
    email.strip().lower()
    for email in os.getenv("ADMIN_EMAILS", "").split(",")
    if email.strip()
}

DEFAULT_DAILY_AI_LIMIT = int(os.getenv("DEFAULT_DAILY_AI_LIMIT", "20"))
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_PDF_PAGES = 50
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/octet-stream",
}

SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", str(_BASE_DIR / "learnflow_local.db"))

OUT_OF_SCOPE_REFUSAL = (
    "죄송합니다. 업로드된 학습 자료 및 포트폴리오 학습 주제와 관련된 질문에만 답변할 수 있습니다."
)

RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.35"))

GAS_CORS_ORIGINS = [
    "https://script.google.com",
    "https://script.googleusercontent.com",
    "http://localhost:3000",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]


def is_admin_email(email: str | None) -> bool:
    if not email:
        return False
    return email.strip().lower() in ADMIN_EMAILS
