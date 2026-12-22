"""
Authentication Service Module for ResearchMate AI.

Provides SQLite-backed user registration and login using salted PBKDF2-SHA256
password hashing with constant-time comparison. Never stores plaintext passwords
or exposes sensitive credential material in logs or return payloads.
"""

import hashlib
import hmac
import logging
import re
import secrets
import sqlite3
from typing import Any, Dict, Optional, Tuple

from src.conversation_store import ConversationStore

PBKDF2_ALGORITHM = "sha256"
PBKDF2_ITERATIONS = 260_000
SALT_BYTES = 16
HASH_PREFIX = "pbkdf2_sha256"

_EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

logger = logging.getLogger("researchmate.auth")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def normalize_email(email: Optional[str]) -> str:
    """Normalize an email address cleanly for consistent lookup and comparison."""
    return (email or "").strip().lower()


def normalize_username(username: Optional[str]) -> str:
    """Trim whitespace around a username."""
    return (username or "").strip()


def validate_email_format(email: str) -> bool:
    """Return True if email matches standard syntactic format without whitespace."""
    return bool(email and _EMAIL_REGEX.fullmatch(email))


def validate_username_format(username: str) -> bool:
    """Return True if username is 3-32 chars using letters, numbers, underscores, dots, or hyphens."""
    return bool(username and _USERNAME_REGEX.fullmatch(username))


def validate_password_strength(password: str) -> Tuple[bool, str]:
    """
    Validate password security requirements:
    - At least 8 characters
    - At least one uppercase letter, one lowercase letter, and one digit
    """
    if not password:
        return False, "Please enter a password."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not any(ch.isupper() for ch in password):
        return False, "Password must include at least one uppercase letter."
    if not any(ch.islower() for ch in password):
        return False, "Password must include at least one lowercase letter."
    if not any(ch.isdigit() for ch in password):
        return False, "Password must include at least one number."
    return True, ""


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
    Inspect stored password hash format without returning or logging secret material.

    Returns one of: 'missing', 'pbkdf2_sha256', 'sha256_hex', 'invalid_format'.
    """
    cleaned = (stored_hash or "").strip()
    if not cleaned:
        return "missing"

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
    Verify a candidate password against a stored PBKDF2-SHA256 hash
    using constant-time comparison.
    """
    if not candidate or not stored_hash:
        return False

    cleaned = stored_hash.strip()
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


def _sanitize_user(user_row: Dict[str, Any]) -> Dict[str, Any]:
    """Strip password_hash before returning user details to the UI or session state."""
    return {
        "user_id": user_row["user_id"],
        "full_name": user_row["full_name"],
        "email": user_row["email"],
        "username": user_row["username"],
        "created_at": user_row.get("created_at"),
    }


def register_user(
    store: ConversationStore,
    full_name: str,
    email: str,
    username: str,
    password: str,
    confirm_password: str,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Validate and register a new user account in SQLite.

    Returns:
        (success, message, safe_user_dict_or_none)
    """
    clean_name = (full_name or "").strip()
    clean_email = normalize_email(email)
    clean_username = normalize_username(username)

    if not clean_name:
        return False, "Please enter your full name.", None
    if len(clean_name) < 2:
        return False, "Full name must be at least 2 characters long.", None

    if not clean_email:
        return False, "Please enter your email address.", None
    if not validate_email_format(clean_email):
        return False, "Please enter a valid email address.", None

    if not clean_username:
        return False, "Please enter a username.", None
    if not validate_username_format(clean_username):
        return (
            False,
            "Username must be 3–32 characters and contain only letters, numbers, underscores, hyphens, or dots.",
            None,
        )

    pw_ok, pw_err = validate_password_strength(password)
    if not pw_ok:
        return False, pw_err, None

    if not confirm_password:
        return False, "Please confirm your password.", None
    if password != confirm_password:
        return False, "Passwords do not match.", None

    if store.get_user_by_email(clean_email):
        logger.warning("Account registration rejected: reason=duplicate_email")
        return False, "An account with this email address already exists.", None

    if store.get_user_by_username(clean_username):
        logger.warning("Account registration rejected: reason=duplicate_username")
        return False, "This username is already taken. Please choose another.", None

    password_hash = hash_password(password)
    try:
        created_user = store.create_user(
            full_name=clean_name,
            email=clean_email,
            username=clean_username,
            password_hash=password_hash,
        )
    except sqlite3.IntegrityError:
        logger.warning("Account registration rejected: reason=unique_constraint")
        return False, "An account with that email or username already exists.", None

    logger.info("Registered new user account (user_id=%s).", created_user["user_id"])
    return True, "Account created successfully", created_user


def authenticate_account(
    store: ConversationStore,
    identifier: str,
    password: str,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Authenticate a user against SQLite using either username or email + password.

    Returns:
        (success, error_message, safe_user_dict_or_none)
    """
    clean_identifier = (identifier or "").strip()
    if not clean_identifier:
        logger.warning("Login validation failed: reason=empty_identifier")
        return False, "Please enter your username or email address.", None

    if not password:
        logger.warning("Login validation failed: reason=empty_password")
        return False, "Please enter your password.", None

    user_row = store.get_user_by_identifier(clean_identifier)
    if not user_row:
        logger.warning("Login rejected: reason=account_not_found")
        return False, "Invalid username/email or password.", None

    if not verify_password_against_hash(password, user_row["password_hash"]):
        logger.warning("Login rejected: reason=invalid_password (user_id=%s).", user_row["user_id"])
        return False, "Invalid username/email or password.", None

    safe_user = _sanitize_user(user_row)
    logger.info("User login succeeded (user_id=%s).", safe_user["user_id"])
    return True, "", safe_user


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
