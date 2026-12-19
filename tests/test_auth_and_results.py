"""
Unit and Integration Tests for:
1. Single-user salted PBKDF2-SHA256 authentication (src/auth.py).
2. Fresh empty New Chat selection on login (ConversationStore.get_or_create_fresh_empty_conversation).
3. Separate per-conversation research result storage & outdated detection (ConversationStore).
4. Conversation isolation across messages, papers, and results.
"""

import logging
import subprocess
import sys

from src.auth import (
    authenticate_user,
    get_auth_config_diagnostics,
    hash_password,
    inspect_hash_format,
    normalize_email,
    reload_auth_env,
    verify_email_against_configured,
    verify_password_against_hash,
)
from src.conversation_store import ConversationStore


def test_hash_and_verify_password_pbkdf2():
    """Verify salted PBKDF2-SHA256 hashing validates correct password and rejects wrong ones."""
    stored = hash_password("MySecretResearchPW!99")
    assert stored.startswith("pbkdf2_sha256$")
    assert "MySecretResearchPW!99" not in stored
    assert verify_password_against_hash("MySecretResearchPW!99", stored) is True
    assert verify_password_against_hash("WrongPassword", stored) is False
    assert verify_password_against_hash("", stored) is False


def test_email_normalization_and_verification():
    """Verify email normalization handles whitespace/casing and validates exact matches."""
    assert normalize_email("  Researcher@Example.COM ") == "researcher@example.com"
    assert verify_email_against_configured("Researcher@Example.COM", "researcher@example.com") is True
    assert verify_email_against_configured("other@example.com", "researcher@example.com") is False
    assert verify_email_against_configured("", "researcher@example.com") is False


def test_authenticate_user_email_and_password(monkeypatch):
    """Verify authenticate_user validates APP_EMAIL and APP_PASSWORD_HASH together."""
    monkeypatch.setenv("APP_EMAIL", "researcher@researchmate.ai")
    monkeypatch.setenv("APP_PASSWORD_HASH", hash_password("CorrectHorseBattery"))
    monkeypatch.delenv("APP_PASSWORD", raising=False)

    # Correct email (with casing/whitespace normalization) and password
    ok, err = authenticate_user("  Researcher@ResearchMate.AI ", "CorrectHorseBattery")
    assert ok is True
    assert err == ""

    # Incorrect email with correct password
    bad_email_ok, bad_email_err = authenticate_user("wrong@researchmate.ai", "CorrectHorseBattery")
    assert bad_email_ok is False
    assert "invalid email address or password" in bad_email_err.lower()

    # Correct email with incorrect password
    bad_pw_ok, bad_pw_err = authenticate_user("researcher@researchmate.ai", "IncorrectPass")
    assert bad_pw_ok is False
    assert "invalid email address or password" in bad_pw_err.lower()

    # Invalid email format
    fmt_ok, fmt_err = authenticate_user("not-an-email", "CorrectHorseBattery")
    assert fmt_ok is False
    assert "valid email" in fmt_err.lower()

    # Empty fields
    empty_email_ok, empty_email_err = authenticate_user("", "CorrectHorseBattery")
    assert empty_email_ok is False
    assert "enter your email" in empty_email_err.lower()

    empty_pw_ok, empty_pw_err = authenticate_user("researcher@researchmate.ai", "")
    assert empty_pw_ok is False
    assert "enter your password" in empty_pw_err.lower()


def test_authenticate_user_missing_config(monkeypatch):
    """Verify missing APP_EMAIL or APP_PASSWORD_HASH fails safely without fallback."""
    monkeypatch.delenv("APP_EMAIL", raising=False)
    monkeypatch.delenv("APP_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    ok, err = authenticate_user("researcher@researchmate.ai", "anything")
    assert ok is False
    assert "not configured" in err.lower()

    # Email present, hash missing
    monkeypatch.setenv("APP_EMAIL", "researcher@researchmate.ai")
    ok2, err2 = authenticate_user("researcher@researchmate.ai", "anything")
    assert ok2 is False
    assert "not configured" in err2.lower()

    # Hash present, email missing
    monkeypatch.delenv("APP_EMAIL", raising=False)
    monkeypatch.setenv("APP_PASSWORD_HASH", hash_password("CorrectHorseBattery"))
    ok3, err3 = authenticate_user("researcher@researchmate.ai", "CorrectHorseBattery")
    assert ok3 is False
    assert "not configured" in err3.lower()


def test_logout_session_cleanup_and_reauth(monkeypatch):
    """Verify logout clears session authentication keys and requires fresh login."""
    monkeypatch.setenv("APP_EMAIL", "researcher@researchmate.ai")
    monkeypatch.setenv("APP_PASSWORD_HASH", hash_password("SecretPass123"))

    session_state = {
        "authenticated": True,
        "authenticated_email": "researcher@researchmate.ai",
        "conversation_id": "conv_abc",
        "active_tab": "summary",
        "login_email_field": "researcher@researchmate.ai",
        "login_password_field": "SecretPass123",
        "login_show_pw": True,
    }

    # Simulate logout key removal performed in sidebar
    for key in (
        "authenticated",
        "authenticated_email",
        "conversation_id",
        "active_tab",
        "login_email_field",
        "login_password_field",
        "login_show_pw",
    ):
        session_state.pop(key, None)

    assert session_state.get("authenticated", False) is False
    assert "conversation_id" not in session_state
    assert "login_password_field" not in session_state
    ok, _ = authenticate_user("researcher@researchmate.ai", "SecretPass123")
    assert ok is True


def test_fresh_new_chat_always_empty_after_prior_conversations(tmp_path):
    """Verify login flow opens a fresh empty chat while preserving old conversations."""
    store = ConversationStore(db_path=tmp_path / "login_new_chat.db")
    c1 = store.create_conversation("Old Study Chat")
    store.add_message(c1, "user", "What is the AUC of Model 3?")
    store.attach_document(c1, "doc_1", "Paper1.pdf", chunk_count=10)

    c2 = store.create_conversation("Another Old Chat")
    store.add_message(c2, "user", "Compare both studies.")

    fresh_id = store.get_or_create_fresh_empty_conversation()
    assert fresh_id not in (c1, c2)
    assert store.get_messages(fresh_id) == []
    assert store.get_conversation_documents(fresh_id) == []
    assert store.get_all_research_results(fresh_id) == {}

    # Old conversations remain intact
    assert len(store.get_messages(c1)) == 1
    assert len(store.get_conversation_documents(c1)) == 1
    assert len(store.get_messages(c2)) == 1


def test_separate_research_results_per_tab_and_outdated_check(tmp_path):
    """Verify each research action stores independently without overwriting others."""
    store = ConversationStore(db_path=tmp_path / "results.db")
    cid = store.create_conversation("Multi-Tab Research")
    store.attach_document(cid, "doc_a", "Paper_A.pdf", 12)
    store.attach_document(cid, "doc_b", "Paper_B.pdf", 15)

    store.save_research_result(
        conversation_id=cid,
        result_type="summary",
        content="Summary of A and B",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
        citations=[{"paper_title": "Paper_A.pdf", "page_number": 1, "similarity_score": 0.9}],
    )
    store.save_research_result(
        conversation_id=cid,
        result_type="comparison",
        content="Comparison matrix A vs B",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
    )
    store.save_research_result(
        conversation_id=cid,
        result_type="literature_review",
        content="Literature review A & B",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
    )

    # All 3 remain independently readable and unchanged
    s_res = store.get_research_result(cid, "summary")
    c_res = store.get_research_result(cid, "comparison")
    l_res = store.get_research_result(cid, "literature_review")
    assert s_res["content"] == "Summary of A and B"
    assert c_res["content"] == "Comparison matrix A vs B"
    assert l_res["content"] == "Literature review A & B"

    # Regenerating Summary replaces ONLY Summary, leaving Comparison & Lit Review intact
    store.save_research_result(
        conversation_id=cid,
        result_type="summary",
        content="Updated Summary v2",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
    )
    assert store.get_research_result(cid, "summary")["content"] == "Updated Summary v2"
    assert store.get_research_result(cid, "comparison")["content"] == "Comparison matrix A vs B"

    # Outdated check when Paper C is added to conversation
    store.attach_document(cid, "doc_c", "Paper_C.pdf", 8)
    current_ids = sorted(d["document_id"] for d in store.get_conversation_documents(cid))
    assert sorted(s_res["document_ids"]) != current_ids


def test_reload_auth_env_overrides_stale_and_preserves_pbkdf2(tmp_path, monkeypatch):
    """Verify reload_auth_env reloads .env from disk, overrides stale env, and keeps '$' intact."""
    monkeypatch.setenv("APP_EMAIL", "stale@old.example")
    monkeypatch.setenv("APP_PASSWORD_HASH", "stale_hash")

    pw = "MyResearchPW$2025!"
    generated = hash_password(pw)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f'APP_EMAIL="  FreshUser@University.EDU "\n'
        f"APP_PASSWORD_HASH={generated}\n",
        encoding="utf-8",
    )

    assert reload_auth_env(env_file) is True
    ok, err = authenticate_user("freshuser@university.edu", pw)
    assert ok is True
    assert err == ""


def test_invalid_hash_format_and_safe_diagnostic_logging(monkeypatch, caplog):
    """Verify malformed hash reports safe config error and logs never leak secrets."""
    secret_email = "secret-researcher@example.com"
    secret_password = "UltraSecretPassword!999"
    malformed_hash = "not_a_valid_pbkdf2_hash_value"

    monkeypatch.setenv("APP_EMAIL", secret_email)
    monkeypatch.setenv("APP_PASSWORD_HASH", malformed_hash)

    assert inspect_hash_format(malformed_hash) == "invalid_format"
    diag = get_auth_config_diagnostics()
    assert diag["email_configured"] is True
    assert diag["email_syntax_valid"] is True
    assert diag["hash_format"] == "invalid_format"

    with caplog.at_level(logging.INFO, logger="researchmate.auth"):
        ok, err = authenticate_user(secret_email, secret_password)

    assert ok is False
    assert "configuration is invalid" in err.lower()
    joined_logs = "\n".join(r.message for r in caplog.records)
    assert "invalid_format" in joined_logs
    assert secret_email not in joined_logs
    assert secret_password not in joined_logs
    assert malformed_hash not in joined_logs


def test_safe_logging_never_leaks_on_mismatch(monkeypatch, caplog):
    """Verify mismatch logs report email_match/password_match booleans without secret text."""
    secret_email = "owner@researchmate.ai"
    secret_pw = "CorrectHorse!42"
    wrong_pw = "WrongGuess!99"
    stored = hash_password(secret_pw)

    monkeypatch.setenv("APP_EMAIL", secret_email)
    monkeypatch.setenv("APP_PASSWORD_HASH", stored)

    with caplog.at_level(logging.INFO, logger="researchmate.auth"):
        ok, err = authenticate_user(secret_email, wrong_pw)

    assert ok is False
    assert "invalid email address or password" in err.lower()
    joined_logs = "\n".join(r.message for r in caplog.records)
    assert "email_match=True" in joined_logs
    assert "password_match=False" in joined_logs
    assert secret_email not in joined_logs
    assert secret_pw not in joined_logs
    assert wrong_pw not in joined_logs
    assert stored not in joined_logs


def test_cli_hash_generator_compatible_with_verifier():
    """Verify python -m src.auth <password> produces a hash verified by verify_password_against_hash."""
    pw = "ResearchMateCliCheck!2025"
    generated = subprocess.check_output(
        [sys.executable, "-m", "src.auth", pw],
        text=True,
    ).strip()
    assert inspect_hash_format(generated) == "pbkdf2_sha256"
    assert verify_password_against_hash(pw, generated) is True
    assert verify_password_against_hash("WrongPass", generated) is False
