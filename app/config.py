import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "fleet.db"))
FD = os.getenv("CMAPSS_SUBSET", "FD001")

# Optional LLM: any OpenAI-compatible endpoint works
# (OpenAI, Groq, Together, or a free local model through Ollama).
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")  # e.g. http://localhost:11434/v1 for Ollama
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

RUL_CAP = 125
CRITICAL_RUL = 30
WARNING_RUL = 60
