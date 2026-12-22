"""
Unit and Integration Tests for:
1. SQLite-backed user registration and login authentication (src/auth.py & src/conversation_store.py).
2. Account persistence across store/application restarts.
3. User-specific conversation, attached paper, insight, and research result isolation.
4. Fresh empty New Chat selection on login and independent per-tab result storage.
"""

import logging
import sqlite3
import pytest

from src.auth import (
    authenticate_account,
    hash_password,
    inspect_hash_format,
    register_user,
    verify_password_against_hash,
)
from src.conversation_store import ConversationStore


def test_hash_and_verify_password_pbkdf2():
    """Verify salted PBKDF2-SHA256 hashing validates correct password and rejects wrong ones."""
    stored = hash_password("MySecretResearchPW!99")
    assert stored.startswith("pbkdf2_sha256$")
    assert inspect_hash_format(stored) == "pbkdf2_sha256"
    assert "MySecretResearchPW!99" not in stored
    assert verify_password_against_hash("MySecretResearchPW!99", stored) is True
    assert verify_password_against_hash("WrongPassword", stored) is False
    assert verify_password_against_hash("", stored) is False


def test_successful_account_creation_and_no_plaintext_storage(tmp_path):
    """Verify valid registration persists salted PBKDF2 hash in SQLite without exposing secrets."""
    db_file = tmp_path / "users_create.db"
    store = ConversationStore(db_path=db_file)

    ok, msg, user = register_user(
        store=store,
        full_name="Dr. Ada Lovelace",
        email="  Ada.Lovelace@University.EDU ",
        username="ada_lovelace",
        password="StrongPassword9!",
        confirm_password="StrongPassword9!",
    )

    assert ok is True
    assert msg == "Account created successfully"
    assert user is not None
    assert user["full_name"] == "Dr. Ada Lovelace"
    assert user["email"] == "ada.lovelace@university.edu"
    assert user["username"] == "ada_lovelace"
    assert "password_hash" not in user

    # Verify DB row stores hash, never plaintext password
    conn = sqlite3.connect(db_file)
    row = conn.execute(
        "SELECT user_id, full_name, email, username, password_hash FROM users WHERE user_id = ?",
        (user["user_id"],),
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[4].startswith("pbkdf2_sha256$")
    assert "StrongPassword9!" not in row[4]


def test_duplicate_email_and_username_rejection(tmp_path):
    """Verify duplicate emails and duplicate usernames (case-insensitive) are rejected."""
    store = ConversationStore(db_path=tmp_path / "users_dup.db")

    ok1, _, _ = register_user(
        store, "Alice Researcher", "alice@lab.org", "alice_r", "StrongPass1!", "StrongPass1!"
    )
    assert ok1 is True

    # Duplicate email (different casing)
    dup_email_ok, dup_email_msg, _ = register_user(
        store, "Alice Two", "ALICE@LAB.ORG", "alice_two", "StrongPass2!", "StrongPass2!"
    )
    assert dup_email_ok is False
    assert "email" in dup_email_msg.lower()

    # Duplicate username (different casing)
    dup_user_ok, dup_user_msg, _ = register_user(
        store, "Another User", "other@lab.org", "Alice_R", "StrongPass2!", "StrongPass2!"
    )
    assert dup_user_ok is False
    assert "username" in dup_user_msg.lower()


def test_registration_validation_errors(tmp_path):
    """Verify invalid email, missing fields, weak password, and password mismatch are rejected."""
    store = ConversationStore(db_path=tmp_path / "users_val.db")

    # Missing full name
    ok, msg, _ = register_user(store, "", "a@b.com", "user_1", "StrongPass1", "StrongPass1")
    assert ok is False
    assert "full name" in msg.lower()

    # Invalid email
    ok, msg, _ = register_user(store, "User One", "not-an-email", "user_1", "StrongPass1", "StrongPass1")
    assert ok is False
    assert "valid email" in msg.lower()

    # Invalid username (contains @)
    ok, msg, _ = register_user(store, "User One", "a@b.com", "user@1", "StrongPass1", "StrongPass1")
    assert ok is False
    assert "username" in msg.lower()

    # Weak password
    ok, msg, _ = register_user(store, "User One", "a@b.com", "user_1", "weak", "weak")
    assert ok is False
    assert "8 characters" in msg.lower()

    # Password mismatch
    ok, msg, _ = register_user(store, "User One", "a@b.com", "user_1", "StrongPass1", "DifferentPass2")
    assert ok is False
    assert "do not match" in msg.lower()


def test_login_by_username_or_email_and_rejections(tmp_path, caplog):
    """Verify login succeeds with either username or email, and rejects wrong password or nonexistent account."""
    store = ConversationStore(db_path=tmp_path / "users_login.db")
    register_user(
        store, "Alan Turing", "alan@bletchley.ac.uk", "aturing", "EnigmaBreaker42", "EnigmaBreaker42"
    )

    # Login with username (case-insensitive)
    ok_u, err_u, user_u = authenticate_account(store, "ATuring", "EnigmaBreaker42")
    assert ok_u is True
    assert err_u == ""
    assert user_u is not None and user_u["username"] == "aturing"
    assert "password_hash" not in user_u

    # Login with email (case-insensitive + whitespace)
    ok_e, err_e, user_e = authenticate_account(store, "  Alan@Bletchley.AC.UK ", "EnigmaBreaker42")
    assert ok_e is True
    assert err_e == ""
    assert user_e is not None and user_e["email"] == "alan@bletchley.ac.uk"

    # Incorrect password + safe logging check
    with caplog.at_level(logging.INFO, logger="researchmate.auth"):
        bad_pw_ok, bad_pw_err, bad_pw_user = authenticate_account(store, "aturing", "WrongPass99")
    assert bad_pw_ok is False
    assert bad_pw_user is None
    assert "invalid username/email or password" in bad_pw_err.lower()
    logs = "\n".join(r.message for r in caplog.records)
    assert "EnigmaBreaker42" not in logs
    assert "WrongPass99" not in logs

    # Nonexistent account
    no_acc_ok, no_acc_err, no_acc_user = authenticate_account(store, "ghost_user", "EnigmaBreaker42")
    assert no_acc_ok is False
    assert no_acc_user is None
    assert "invalid username/email or password" in no_acc_err.lower()


def test_account_persistence_after_restart(tmp_path):
    """Verify registered accounts remain persisted and usable after re-instantiating store/restart."""
    db_file = tmp_path / "persisted_accounts.db"
    store_before_restart = ConversationStore(db_path=db_file)
    ok, _, created = register_user(
        store_before_restart,
        "Marie Curie",
        "marie@radium.org",
        "mcurie",
        "Polonium1898!",
        "Polonium1898!",
    )
    assert ok is True
    assert created is not None

    # Simulate fresh application/computer restart using new ConversationStore pointing to same SQLite DB
    store_after_restart = ConversationStore(db_path=db_file)
    login_ok, err, logged_in = authenticate_account(store_after_restart, "mcurie", "Polonium1898!")
    assert login_ok is True
    assert err == ""
    assert logged_in is not None
    assert logged_in["user_id"] == created["user_id"]


def test_logout_clears_session_and_requires_relogin(tmp_path):
    """Verify logout clears session auth/workspace keys while preserving SQLite user account."""
    store = ConversationStore(db_path=tmp_path / "logout_test.db")
    ok, _, user = register_user(
        store, "Grace Hopper", "grace@navy.mil", "ghopper", "Compiler1952!", "Compiler1952!"
    )
    assert ok is True and user is not None

    session_state = {
        "authenticated": True,
        "authenticated_user": user,
        "conversation_id": "conv_123",
        "active_tab": "summary",
        "login_identifier_field": "ghopper",
        "login_password_field": "Compiler1952!",
    }

    for key in (
        "authenticated",
        "authenticated_user",
        "conversation_id",
        "active_tab",
        "login_identifier_field",
        "login_password_field",
    ):
        session_state.pop(key, None)

    assert session_state.get("authenticated", False) is False
    assert "authenticated_user" not in session_state
    assert "conversation_id" not in session_state

    # Account still exists for re-login
    relogin_ok, _, _ = authenticate_account(store, "grace@navy.mil", "Compiler1952!")
    assert relogin_ok is True


def test_user_specific_conversation_and_research_data_isolation(tmp_path):
    """Verify User A's conversations, papers, messages, insights, and results are strictly isolated from User B."""
    store = ConversationStore(db_path=tmp_path / "isolation.db")
    _, _, user_a = register_user(store, "User A", "a@example.com", "user_a", "PassUserA1!", "PassUserA1!")
    _, _, user_b = register_user(store, "User B", "b@example.com", "user_b", "PassUserB1!", "PassUserB1!")
    uid_a = user_a["user_id"]
    uid_b = user_b["user_id"]

    # User A creates a conversation, uploads a paper, sends a message, generates a summary, saves insight
    conv_a = store.create_conversation("User A Secret Study", user_id=uid_a)
    store.attach_document(conv_a, "doc_secret_a", "SecretPaperA.pdf", chunk_count=14, user_id=uid_a)
    store.add_message(conv_a, "user", "Summarize SecretPaperA", user_id=uid_a)
    store.add_message(conv_a, "assistant", "Secret findings from A", user_id=uid_a)
    store.save_research_result(
        conv_a,
        "summary",
        "Private Summary A",
        document_ids=["doc_secret_a"],
        paper_titles=["SecretPaperA.pdf"],
        user_id=uid_a,
    )
    ins_a = store.save_insight("Private Insight A", "summary", "Confidential A", ["doc_secret_a"], user_id=uid_a)

    # User B creates their own conversation
    conv_b = store.create_conversation("User B Own Study", user_id=uid_b)
    store.attach_document(conv_b, "doc_b", "PaperB.pdf", chunk_count=5, user_id=uid_b)

    # List visibility is strictly isolated
    convs_for_a = store.list_conversations(user_id=uid_a)
    convs_for_b = store.list_conversations(user_id=uid_b)
    assert [c["id"] for c in convs_for_a] == [conv_a]
    assert [c["id"] for c in convs_for_b] == [conv_b]
    assert [i["id"] for i in store.list_insights(user_id=uid_a)] == [ins_a]
    assert store.list_insights(user_id=uid_b) == []

    # Cross-user read attempts return None / empty
    assert store.get_conversation(conv_a, user_id=uid_b) is None
    assert store.get_messages(conv_a, user_id=uid_b) == []
    assert store.get_conversation_documents(conv_a, user_id=uid_b) == []
    assert store.get_research_result(conv_a, "summary", user_id=uid_b) is None
    assert store.get_all_research_results(conv_a, user_id=uid_b) == {}

    # Cross-user mutation attempts are blocked
    assert store.rename_conversation(conv_a, "Hijacked", user_id=uid_b) is False
    assert store.delete_conversation(conv_a, user_id=uid_b) is False
    assert store.remove_document(conv_a, "doc_secret_a", user_id=uid_b) is False
    assert store.delete_insight(ins_a, user_id=uid_b) is False

    with pytest.raises(PermissionError):
        store.add_message(conv_a, "user", "Unauthorized", user_id=uid_b)
    with pytest.raises(PermissionError):
        store.attach_document(conv_a, "doc_b", "PaperB.pdf", user_id=uid_b)
    with pytest.raises(PermissionError):
        store.save_research_result(conv_a, "comparison", "Hijack", ["doc_b"], user_id=uid_b)

    # Verify User A's data remains untouched
    assert store.get_conversation(conv_a, user_id=uid_a)["title"] == "User A Secret Study"
    assert len(store.get_messages(conv_a, user_id=uid_a)) == 2
    assert store.get_research_result(conv_a, "summary", user_id=uid_a)["content"] == "Private Summary A"


def test_fresh_new_chat_always_empty_after_prior_conversations(tmp_path):
    """Verify login flow opens a fresh empty chat while preserving user's old conversations."""
    store = ConversationStore(db_path=tmp_path / "login_new_chat.db")
    _, _, user = register_user(store, "Tester", "t@example.com", "tester1", "TestPass123!", "TestPass123!")
    uid = user["user_id"]

    c1 = store.create_conversation("Old Study Chat", user_id=uid)
    store.add_message(c1, "user", "What is the AUC of Model 3?", user_id=uid)
    store.attach_document(c1, "doc_1", "Paper1.pdf", chunk_count=10, user_id=uid)

    c2 = store.create_conversation("Another Old Chat", user_id=uid)
    store.add_message(c2, "user", "Compare both studies.", user_id=uid)

    fresh_id = store.get_or_create_fresh_empty_conversation(user_id=uid)
    assert fresh_id not in (c1, c2)
    assert store.get_messages(fresh_id, user_id=uid) == []
    assert store.get_conversation_documents(fresh_id, user_id=uid) == []
    assert store.get_all_research_results(fresh_id, user_id=uid) == {}

    # Old conversations remain intact
    assert len(store.get_messages(c1, user_id=uid)) == 1
    assert len(store.get_conversation_documents(c1, user_id=uid)) == 1
    assert len(store.get_messages(c2, user_id=uid)) == 1


def test_separate_research_results_per_tab_and_outdated_check(tmp_path):
    """Verify each research action stores independently without overwriting others."""
    store = ConversationStore(db_path=tmp_path / "results.db")
    _, _, user = register_user(store, "Res", "r@example.com", "res1", "ResPass123!", "ResPass123!")
    uid = user["user_id"]

    cid = store.create_conversation("Multi-Tab Research", user_id=uid)
    store.attach_document(cid, "doc_a", "Paper_A.pdf", 12, user_id=uid)
    store.attach_document(cid, "doc_b", "Paper_B.pdf", 15, user_id=uid)

    store.save_research_result(
        conversation_id=cid,
        result_type="summary",
        content="Summary of A and B",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
        citations=[{"paper_title": "Paper_A.pdf", "page_number": 1, "similarity_score": 0.9}],
        user_id=uid,
    )
    store.save_research_result(
        conversation_id=cid,
        result_type="comparison",
        content="Comparison matrix A vs B",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
        user_id=uid,
    )
    store.save_research_result(
        conversation_id=cid,
        result_type="literature_review",
        content="Literature review A & B",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
        user_id=uid,
    )

    s_res = store.get_research_result(cid, "summary", user_id=uid)
    c_res = store.get_research_result(cid, "comparison", user_id=uid)
    l_res = store.get_research_result(cid, "literature_review", user_id=uid)
    assert s_res["content"] == "Summary of A and B"
    assert c_res["content"] == "Comparison matrix A vs B"
    assert l_res["content"] == "Literature review A & B"

    # Regenerating Summary replaces ONLY Summary
    store.save_research_result(
        conversation_id=cid,
        result_type="summary",
        content="Updated Summary v2",
        document_ids=["doc_a", "doc_b"],
        paper_titles=["Paper_A.pdf", "Paper_B.pdf"],
        user_id=uid,
    )
    assert store.get_research_result(cid, "summary", user_id=uid)["content"] == "Updated Summary v2"
    assert store.get_research_result(cid, "comparison", user_id=uid)["content"] == "Comparison matrix A vs B"

    # Outdated check when Paper C is added
    store.attach_document(cid, "doc_c", "Paper_C.pdf", 8, user_id=uid)
    current_ids = sorted(d["document_id"] for d in store.get_conversation_documents(cid, user_id=uid))
    assert sorted(s_res["document_ids"]) != current_ids
