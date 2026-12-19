"""
Unit and Integration Tests for:
1. Single-user salted PBKDF2-SHA256 authentication (src/auth.py).
2. Fresh empty New Chat selection on login (ConversationStore.get_or_create_fresh_empty_conversation).
3. Separate per-conversation research result storage & outdated detection (ConversationStore).
4. Conversation isolation across messages, papers, and results.
"""

from src.auth import authenticate_user, hash_password, verify_password_against_hash
from src.conversation_store import ConversationStore


def test_hash_and_verify_password_pbkdf2():
    """Verify salted PBKDF2-SHA256 hashing validates correct password and rejects wrong ones."""
    stored = hash_password("MySecretResearchPW!99")
    assert stored.startswith("pbkdf2_sha256$")
    assert "MySecretResearchPW!99" not in stored
    assert verify_password_against_hash("MySecretResearchPW!99", stored) is True
    assert verify_password_against_hash("WrongPassword", stored) is False
    assert verify_password_against_hash("", stored) is False


def test_authenticate_user_env_hash(monkeypatch):
    """Verify authenticate_user reads APP_PASSWORD_HASH from environment securely."""
    monkeypatch.setenv("APP_PASSWORD_HASH", hash_password("CorrectHorseBattery"))
    monkeypatch.delenv("APP_PASSWORD", raising=False)

    ok, err = authenticate_user("CorrectHorseBattery")
    assert ok is True
    assert err == ""

    bad_ok, bad_err = authenticate_user("IncorrectPass")
    assert bad_ok is False
    assert "Incorrect password" in bad_err

    empty_ok, empty_err = authenticate_user("")
    assert empty_ok is False
    assert "enter your password" in empty_err.lower()


def test_authenticate_user_missing_config(monkeypatch):
    """Verify missing password configuration fails safely without hardcoded password fallback."""
    monkeypatch.delenv("APP_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    ok, err = authenticate_user("anything")
    assert ok is False
    assert "not configured" in err.lower()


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
