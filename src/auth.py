"""
Authentication Utility Module for ResearchMate AI.

Provides single-user email and salted PBKDF2-SHA256 password authentication
with constant-time verification, reading configuration strictly from
environment variables or Streamlit secrets.
"""

import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
from typing import Optional, Tuple
from dotenv import load_dotenv

PBKDF2_ALGORITHM = "sha256"
PBKDF2_ITERATIONS = 260_000
SALT_BYTES = 16
HASH_PREFIX = "pbkdf2_sha256"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

logger = logging.getLogger("researchmate.auth")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def normalize_email(email: Optional[str]) -> str:
    """Normalize an email address cleanly for consistent comparison."""
    return (email or "").strip().lower()


def _is_valid_email_syntax(email: str) -> bool:
    """Perform lightweight syntactic email check without logging values."""
    if not email or "@" not in email:
        return False
    local, _, domain = email.partition("@")
    return bool(local and domain and "." in domain and not any(ch.isspace() for ch in email))


def _strip_wrapping_quotes(value: str) -> str:
    """Remove accidental matching single/double quotes around env values."""
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        return cleaned[1:-1].strip()
    return cleaned


def reload_auth_env(env_path: Optional[Path] = None) -> bool:
    """
    Explicitly load or reload authentication environment variables from project .env.

    Uses override=True and interpolate=False so .env edits take effect immediately
    and '$' characters inside PBKDF2 hashes are never treated as variable expansions.
    """
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target.exists():
        logger.warning("Project .env file was not found at expected root path.")
        return False

    loaded = load_dotenv(dotenv_path=target, override=True, interpolate=False)
    logger.info(
        "Reloaded .env from project root (loaded=%s, app_email_set=%s, app_password_hash_set=%s).",
        bool(loaded),
        bool(_strip_wrapping_quotes(os.getenv("APP_EMAIL", ""))),
        bool(_strip_wrapping_quotes(os.getenv("APP_PASSWORD_HASH", ""))),
    )
    return bool(loaded)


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
    if iterations <= 0:
        raise ValueError("Iterations must be positive.")

    actual_salt = salt if salt is not None else secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        actual_salt,
        iterations,
    )
    return f"{HASH_PREFIX}${iterations}${actual_salt.hex()}${digest.hex()}"


def inspect_hash_format(stored_hash: str) -> str:
    """
    Inspect stored password hash format without returning or logging any secret material.

    Returns one of: 'missing', 'placeholder', 'pbkdf2_sha256', 'sha256_hex', 'invalid_format'.
    """
    cleaned = _strip_wrapping_quotes(stored_hash or "")
    if not cleaned:
        return "missing"
    if "your_generated_password_hash" in cleaned or "replace_with" in cleaned:
        return "placeholder"

    if cleaned.startswith(f"{HASH_PREFIX}$"):
        parts = cleaned.split("$")
        if len(parts) != 4:
            return "invalid_format"
        _, iter_str, salt_hex, digest_hex = parts
        try:
            iterations = int(iter_str)
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(digest_hex)
        except ValueError:
            return "invalid_format"
        if iterations <= 0 or not salt or len(expected) != 32:
            return "invalid_format"
        return "pbkdf2_sha256"

    if len(cleaned) == 64:
        try:
            bytes.fromhex(cleaned)
            return "sha256_hex"
        except ValueError:
            return "invalid_format"

    return "invalid_format"


def verify_password_against_hash(candidate: str, stored_hash: str) -> bool:
    """
    Verify a candidate password against a stored PBKDF2-SHA256 hash (or raw SHA-256 hex)
    using constant-time comparison.
    """
    if not candidate or not stored_hash:
        return False

    cleaned = _strip_wrapping_quotes(stored_hash)
    hash_kind = inspect_hash_format(cleaned)

    if hash_kind == "pbkdf2_sha256":
        _, iter_str, salt_hex, digest_hex = cleaned.split("$")
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            PBKDF2_ALGORITHM,
            candidate.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(actual, expected)

    if hash_kind == "sha256_hex":
        expected_sha = bytes.fromhex(cleaned)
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


def get_auth_config_diagnostics(st_secrets: Optional[object] = None) -> dict:
    """
    Return safe diagnostic metadata about auth configuration without exposing
    any email address, password, or hash value.
    """
    raw_env_email = _strip_wrapping_quotes(os.getenv("APP_EMAIL", ""))
    raw_env_hash = _strip_wrapping_quotes(os.getenv("APP_PASSWORD_HASH", ""))

    email_source = "missing"
    configured_email = ""
    if raw_env_email:
        email_source = "env"
        configured_email = normalize_email(raw_env_email)
    elif st_secrets is not None:
        try:
            sec_email = _strip_wrapping_quotes(str(st_secrets.get("APP_EMAIL", "")))  # type: ignore[attr-defined]
            if sec_email:
                email_source = "st_secrets"
                configured_email = normalize_email(sec_email)
        except Exception:
            pass

    hash_source = "missing"
    raw_hash = ""
    if raw_env_hash:
        hash_source = "env"
        raw_hash = raw_env_hash
    elif st_secrets is not None:
        try:
            sec_hash = _strip_wrapping_quotes(str(st_secrets.get("APP_PASSWORD_HASH", "")))  # type: ignore[attr-defined]
            if sec_hash:
                hash_source = "st_secrets"
                raw_hash = sec_hash
        except Exception:
            pass

    return {
        "env_file_exists": DEFAULT_ENV_PATH.exists(),
        "email_configured": bool(configured_email),
        "email_source": email_source,
        "email_syntax_valid": _is_valid_email_syntax(configured_email),
        "hash_source": hash_source,
        "hash_format": inspect_hash_format(raw_hash),
    }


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
        logger.warning("Login validation failed: reason=empty_email")
        return False, "Please enter your email address."

    if not _is_valid_email_syntax(clean_email):
        logger.warning("Login validation failed: reason=invalid_email_syntax")
        return False, "Please enter a valid email address."

    if not password:
        logger.warning("Login validation failed: reason=empty_password")
        return False, "Please enter your password."

    configured_email = get_configured_email(st_secrets=st_secrets)
    stored_hash = get_configured_password_hash(st_secrets=st_secrets)
    diag = get_auth_config_diagnostics(st_secrets=st_secrets)

    if not configured_email or not stored_hash:
        logger.warning(
            "Authentication configuration incomplete: email_configured=%s, email_source=%s, hash_status=%s, env_file_exists=%s",
            diag["email_configured"],
            diag["email_source"],
            diag["hash_format"],
            diag["env_file_exists"],
        )
        return (
            False,
            "Authentication is not configured. Please set APP_EMAIL and APP_PASSWORD_HASH in your .env file.",
        )

    if not diag["email_syntax_valid"]:
        logger.warning(
            "Authentication configuration invalid: APP_EMAIL has invalid email syntax (source=%s).",
            diag["email_source"],
        )
        return (
            False,
            "Authentication configuration is invalid. Please check APP_EMAIL in your .env file.",
        )

    if diag["hash_format"] not in ("pbkdf2_sha256", "sha256_hex"):
        logger.warning(
            "Authentication configuration invalid: APP_PASSWORD_HASH has format=%s (source=%s).",
            diag["hash_format"],
            diag["hash_source"],
        )
        return (
            False,
            "Authentication configuration is invalid. Please regenerate APP_PASSWORD_HASH in your .env file.",
        )

    email_ok = verify_email_against_configured(clean_email, configured_email)
    password_ok = verify_password_against_hash(password, stored_hash)

    if email_ok and password_ok:
        logger.info("Authentication succeeded (hash_format=%s).", diag["hash_format"])
        return True, ""

    logger.warning(
        "Authentication rejected: email_match=%s, password_match=%s, hash_format=%s.",
        email_ok,
        password_ok,
        diag["hash_format"],
    )
    return False, "Invalid email address or password. Please try again."


if __name__ == "__main__":
    import getpass
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] != "--prompt":
        print(hash_password(sys.argv[1]))
    elif "--prompt" in sys.argv:
        pw = getpass.getpass("Enter password to hash: ")
        if not pw:
            print("Password cannot be empty.", file=sys.stderr)
            sys.exit(1)
        print(hash_password(pw))
    else:
        print("Usage: python -m src.auth <password>  (or: python -m src.auth --prompt)")
        sys.exit(1)
