"""
Authentication Utility Module for ResearchMate AI.

Provides salted PBKDF2-SHA256 password hashing and constant-time verification
without storing or exposing plain-text passwords in source code or session state.
"""

import hashlib
import hmac
import os
import secrets
from typing import Optional, Tuple

PBKDF2_ALGORITHM = "sha256"
PBKDF2_ITERATIONS = 260_000
SALT_BYTES = 16
HASH_PREFIX = "pbkdf2_sha256"


def hash_password(password: str, salt: Optional[bytes] = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    """
    Create a salted PBKDF2-SHA256 hash string for secure storage.

    Format: pbkdf2_sha256$<iterations>$<salt_hex>$<digest_hex>
    """
    if not password:
        raise ValueError("Password cannot be empty.")

    actual_salt = salt if salt is not None else secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        actual_salt,
        iterations,
    )
    return f"{HASH_PREFIX}${iterations}${actual_salt.hex()}${digest.hex()}"


def verify_password_against_hash(candidate: str, stored_hash: str) -> bool:
    """
    Verify a candidate password against a stored PBKDF2-SHA256 hash (or raw SHA-256 hex)
    using constant-time comparison.
    """
    if not candidate or not stored_hash:
        return False

    cleaned = stored_hash.strip()
    if cleaned.startswith(f"{HASH_PREFIX}$"):
        parts = cleaned.split("$")
        if len(parts) != 4:
            return False
        _, iter_str, salt_hex, digest_hex = parts
        try:
            iterations = int(iter_str)
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(digest_hex)
        except ValueError:
            return False

        actual = hashlib.pbkdf2_hmac(
            PBKDF2_ALGORITHM,
            candidate.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(actual, expected)

    # Support plain SHA-256 hex digest if configured by user
    if len(cleaned) == 64:
        try:
            expected_sha = bytes.fromhex(cleaned)
        except ValueError:
            return False
        actual_sha = hashlib.sha256(candidate.encode("utf-8")).digest()
        return hmac.compare_digest(actual_sha, expected_sha)

    return False


def get_configured_password_hash(st_secrets: Optional[object] = None) -> str:
    """
    Retrieve the configured password hash from environment variables or Streamlit secrets.
    Falls back to hashing APP_PASSWORD in memory if only APP_PASSWORD is provided.
    Never exposes or logs the plain password.
    """
    env_hash = os.getenv("APP_PASSWORD_HASH", "").strip()
    if env_hash and "replace_with" not in env_hash:
        return env_hash

    if st_secrets is not None:
        try:
            sec_hash = str(st_secrets.get("APP_PASSWORD_HASH", "")).strip()  # type: ignore[attr-defined]
            if sec_hash and "replace_with" not in sec_hash:
                return sec_hash
        except Exception:
            pass

    # Optional fallback if user placed APP_PASSWORD in .env without pre-hashing
    env_plain = os.getenv("APP_PASSWORD", "").strip()
    if env_plain:
        return hash_password(env_plain)

    if st_secrets is not None:
        try:
            sec_plain = str(st_secrets.get("APP_PASSWORD", "")).strip()  # type: ignore[attr-defined]
            if sec_plain:
                return hash_password(sec_plain)
        except Exception:
            pass

    return ""


def authenticate_user(candidate: str, st_secrets: Optional[object] = None) -> Tuple[bool, str]:
    """
    Validate a login attempt.

    Returns:
        (is_authenticated, error_message_if_failed)
    """
    if not candidate:
        return False, "Please enter your password."

    stored_hash = get_configured_password_hash(st_secrets=st_secrets)
    if not stored_hash:
        return (
            False,
            "Authentication is not configured. Set APP_PASSWORD_HASH in your .env file.",
        )

    if verify_password_against_hash(candidate, stored_hash):
        return True, ""

    return False, "Incorrect password. Please try again."


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.auth <password>")
        sys.exit(1)
    print(hash_password(sys.argv[1]))
