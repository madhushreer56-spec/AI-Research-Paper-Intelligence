"""
Application Configuration and Settings Module.

Centralizes all directory paths, hyperparameter settings,
and environment variables loaded from the .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file at the project root
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=True, interpolate=False)

# ---------------------------------------------------------
# Storage & Directory Paths
# ---------------------------------------------------------
UPLOAD_DIR = ROOT_DIR / os.getenv("UPLOAD_DIR", "data/uploaded_papers")
PROCESSED_DIR = ROOT_DIR / os.getenv("PROCESSED_DIR", "data/processed")
CHROMA_DIR = ROOT_DIR / os.getenv("CHROMA_DIR", "database/chroma_db")
CONVERSATION_DB_PATH = ROOT_DIR / os.getenv("CONVERSATION_DB_PATH", "database/conversations.db")

# Ensure required directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
CONVERSATION_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# Embedding & Vector Database Settings
# ---------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
CHROMA_COLLECTION_NAME = "research_papers"

# ---------------------------------------------------------
# Chunking Hyperparameters
# ---------------------------------------------------------
# Chunk size represents approximate character count per segment
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
# Overlap ensures context continuity across chunk boundaries
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

# ---------------------------------------------------------
# LLM Provider Configuration
# ---------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Default Model Names per Provider
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ---------------------------------------------------------
# Authentication Configuration
# ---------------------------------------------------------
APP_EMAIL = os.getenv("APP_EMAIL", "").strip()
APP_PASSWORD_HASH = os.getenv("APP_PASSWORD_HASH", "").strip()
