import os
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# LLM & EMBEDDING CONFIGURATION
# ==========================================

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")

MODEL = os.getenv("OLLAMA_MODEL")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

def _parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


MAX_TOOL_ROUNDS = 5
DEBUG = _parse_bool_env("DEBUG", default=False)


# ==========================================
# RAG CONFIGURATION
# ==========================================

DOCS_DIR = "knowledge_base"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

CACHE_DIR = ".cache"
CACHE_NPZ_PATH = os.path.join(CACHE_DIR, ".rag_cache.npz")
CACHE_META_PATH = os.path.join(CACHE_DIR, ".rag_cache_meta.json")
