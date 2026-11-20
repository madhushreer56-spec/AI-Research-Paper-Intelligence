"""
Unit tests for Phase 1 Setup & Configuration.
Verifies project structure, environment loading, and core directories.
"""

from pathlib import Path
from config.settings import (
    ROOT_DIR,
    UPLOAD_DIR,
    PROCESSED_DIR,
    CHROMA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME,
)


def test_project_root_exists():
    """Verify that root directory points to a valid path."""
    assert ROOT_DIR.exists()
    assert (ROOT_DIR / "requirements.txt").exists()
    assert (ROOT_DIR / ".gitignore").exists()


def test_core_directories_exist():
    """Verify that required runtime directories exist."""
    assert UPLOAD_DIR.exists()
    assert PROCESSED_DIR.exists()
    assert CHROMA_DIR.exists()


def test_default_hyperparameters():
    """Verify that default chunking and embedding settings are valid."""
    assert isinstance(CHUNK_SIZE, int)
    assert CHUNK_SIZE > 0
    assert isinstance(CHUNK_OVERLAP, int)
    assert CHUNK_OVERLAP >= 0
    assert CHUNK_OVERLAP < CHUNK_SIZE
    assert EMBEDDING_MODEL_NAME == "all-MiniLM-L6-v2"


def test_env_templates_exist():
    """Verify presence of .env and .env.example files."""
    assert (ROOT_DIR / ".env.example").exists()
    assert (ROOT_DIR / ".env").exists()
