"""
General Utility and Helper Functions for AI Research Paper Intelligence Platform.
"""

import hashlib
import uuid
from pathlib import Path


def get_unique_filepath(directory: Path, filename: str) -> Path:
    """
    Generate a non-colliding file path in the given directory.
    If 'paper.pdf' already exists, it returns 'paper_1.pdf', 'paper_2.pdf', etc.

    Args:
        directory (Path): Target directory path.
        filename (str): Desired original filename.

    Returns:
        Path: A unique Path object that does not exist on disk yet.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    base_path = Path(filename)
    stem = base_path.stem
    suffix = base_path.suffix

    candidate = directory / filename
    counter = 1

    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1

    return candidate


def generate_doc_id(filename: str, content: bytes | None = None) -> str:
    """
    Generate a unique document identifier.
    Uses a SHA-256 hash prefix if content is provided, or a random UUID string.

    Args:
        filename (str): The original document filename.
        content (bytes, optional): Document content bytes for deterministic hashing.

    Returns:
        str: A unique identifier string (e.g., 'doc_a1b2c3d4e5f6').
    """
    if content:
        content_hash = hashlib.sha256(content).hexdigest()[:12]
        clean_stem = "".join(c for c in Path(filename).stem if c.isalnum() or c in ("_", "-"))[:16]
        return f"doc_{clean_stem}_{content_hash}"
    
    unique_suffix = uuid.uuid4().hex[:8]
    clean_stem = "".join(c for c in Path(filename).stem if c.isalnum() or c in ("_", "-"))[:16]
    return f"doc_{clean_stem}_{unique_suffix}"


def format_file_size(size_bytes: int) -> str:
    """
    Convert a raw byte count into a human-readable size string (KB or MB).

    Args:
        size_bytes (int): File size in bytes.

    Returns:
        str: Formatted string, e.g., '450.2 KB' or '3.4 MB'.
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
