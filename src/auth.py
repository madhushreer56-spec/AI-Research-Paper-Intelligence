"""
Authentication Utility Module for ResearchMate AI.

Provides single-user email and salted PBKDF2-SHA256 password authentication
with constant-time verification, reading configuration strictly from
environment variables or Streamlit secrets.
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


def normalize_email(email: Optional[str]) -> str:
    """Normalize an email address cleanly for consistent comparison."""
    return (email or "").strip().lower()


def _strip_wrapping_quotes(value: str) -> str:
    """Remove accidental matching single/double quotes around env values."""
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        return cleaned[1:-1].strip()
    return cleaned


def hash_password(
    password: str,
    salt: Optional[bytes] = None,
    iterations: int = PBKDF2_ITERATIONS,
) -> str:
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

    cleaned = _strip_wrapping_quotes(stored_hash)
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


def verify_email_against_configured(candidate_email: str, configured_email: str) -> bool:
    """Compare candidate email against permitted email using constant-time comparison."""
    cand = normalize_email(candidate_email)
    conf = normalize_email(configured_email)
    if not cand or not conf:
        return False
    return hmac.compare_digest(cand.encode("utf-8"), conf.encode("utf-8"))


def get_configured_email(st_secrets: Optional[object] = None) -> str:
    """Retrieve permitted single-user email from APP_EMAIL env var or Streamlit secrets."""
    env_email = _strip_wrapping_quotes(os.getenv("APP_EMAIL", ""))
    if env_email:
        return normalize_email(env_email)

    if st_secrets is not None:
        try:
            sec_email = _strip_wrapping_quotes(str(st_secrets.get("APP_EMAIL", "")))  # type: ignore[attr-defined]
            if sec_email:
                return normalize_email(sec_email)
        except Exception:
            pass
    return ""


def get_configured_password_hash(st_secrets: Optional[object] = None) -> str:
    """
    Retrieve the configured password hash from APP_PASSWORD_HASH env var or Streamlit secrets.
    Rejects template placeholders and never exposes or logs plain passwords.
    """
    env_hash = _strip_wrapping_quotes(os.getenv("APP_PASSWORD_HASH", ""))
    if env_hash and "your_generated_password_hash" not in env_hash and "replace_with" not in env_hash:
        return env_hash

    if st_secrets is not None:
        try:
            sec_hash = _strip_wrapping_quotes(str(st_secrets.get("APP_PASSWORD_HASH", "")))  # type: ignore[attr-defined]
            if sec_hash and "your_generated_password_hash" not in sec_hash and "replace_with" not in sec_hash:
                return sec_hash
        except Exception:
            pass

    return ""


def authenticate_user(
    email: str,
    password: str,
    st_secrets: Optional[object] = None,
) -> Tuple[bool, str]:
    """
    Validate a single-user email + password login attempt.

    Returns:
        (is_authenticated, validation_or_error_message)
    """
    clean_email = normalize_email(email)
    if not clean_email:
        return False, "Please enter your email address."

    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        return False, "Please enter a valid email address."

    if not password:
        return False, "Please enter your password."

    configured_email = get_configured_email(st_secrets=st_secrets)
    stored_hash = get_configured_password_hash(st_secrets=st_secrets)

    if not configured_email or not stored_hash:
        return (
            False,
            "Authentication is not configured. Please set APP_EMAIL and APP_PASSWORD_HASH in your .env file.",
        )

    email_ok = verify_email_against_configured(clean_email, configured_email)
    password_ok = verify_password_against_hash(password, stored_hash)

    if email_ok and password_ok:
        return True, ""

    return False, "Invalid email address or password. Please try again."


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.auth <password>")
        sys.exit(1)
    print(hash_password(sys.argv[1]))
