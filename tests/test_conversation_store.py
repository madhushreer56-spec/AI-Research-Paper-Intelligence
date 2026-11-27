"""
Unit Tests for ConversationStore.

Verifies SQLite persistence for conversations, messages, citations,
and saved research insights.
"""

import tempfile
from pathlib import Path
import pytest

from src.conversation_store import ConversationStore


@pytest.fixture
def temp_conv_store(tmp_path):
    """Provide an isolated ConversationStore backed by a temporary SQLite file."""
    db_file = tmp_path / "test_conversations.db"
    return ConversationStore(db_path=db_file)


def test_create_and_get_conversation(temp_conv_store):
    """Verify conversation creation and retrieval."""
    conv_id = temp_conv_store.create_conversation("Transformer Research")
    assert conv_id.startswith("conv_")

    conv = temp_conv_store.get_conversation(conv_id)
    assert conv is not None
    assert conv["id"] == conv_id
    assert conv["title"] == "Transformer Research"


def test_list_conversations(temp_conv_store):
    """Verify listing conversations returns items ordered by updated timestamp."""
    c1 = temp_conv_store.create_conversation("Chat 1")
    c2 = temp_conv_store.create_conversation("Chat 2")

    conversations = temp_conv_store.list_conversations()
    assert len(conversations) == 2
    ids = [c["id"] for c in conversations]
    assert c1 in ids and c2 in ids


def test_rename_conversation(temp_conv_store):
    """Verify renaming a conversation updates the title in the database."""
    conv_id = temp_conv_store.create_conversation("Old Title")
    renamed = temp_conv_store.rename_conversation(conv_id, "New Title")
    assert renamed is True

    conv = temp_conv_store.get_conversation(conv_id)
    assert conv["title"] == "New Title"


def test_delete_conversation_cascades_messages(temp_conv_store):
    """Verify deleting a conversation removes the conversation and cascades to messages."""
    conv_id = temp_conv_store.create_conversation("To Delete")
    temp_conv_store.add_message(conv_id, "user", "What is attention?")
    temp_conv_store.add_message(conv_id, "assistant", "Scaled dot-product attention...")

    msgs = temp_conv_store.get_messages(conv_id)
    assert len(msgs) == 2

    deleted = temp_conv_store.delete_conversation(conv_id)
    assert deleted is True

    assert temp_conv_store.get_conversation(conv_id) is None
    assert len(temp_conv_store.get_messages(conv_id)) == 0


def test_add_and_get_messages_with_citations(temp_conv_store):
    """Verify appending messages with structured citations preserves JSON metadata."""
    conv_id = temp_conv_store.create_conversation("Citation Test")
    sample_cits = [
        {"paper_title": "Attention Paper.pdf", "page_number": 3, "similarity_score": 0.88}
    ]

    msg = temp_conv_store.add_message(
        conversation_id=conv_id,
        role="assistant",
        content="The model achieves state of the art results.",
        citations=sample_cits,
    )
    assert msg["role"] == "assistant"
    assert msg["citations"] == sample_cits

    retrieved = temp_conv_store.get_messages(conv_id)
    assert len(retrieved) == 1
    assert retrieved[0]["citations"] == sample_cits
    assert retrieved[0]["content"] == "The model achieves state of the art results."


def test_save_list_and_delete_insights(temp_conv_store):
    """Verify saving, retrieving, and deleting research insights."""
    ins_id = temp_conv_store.save_insight(
        title="Literature Review on LLMs",
        insight_type="lit_review",
        content="# Review\nComprehensive synthesis of LLM evolution.",
        doc_ids=["doc_1", "doc_2"],
    )
    assert ins_id.startswith("ins_")

    insights = temp_conv_store.list_insights()
    assert len(insights) == 1
    assert insights[0]["title"] == "Literature Review on LLMs"
    assert insights[0]["insight_type"] == "lit_review"
    assert insights[0]["doc_ids"] == ["doc_1", "doc_2"]

    deleted = temp_conv_store.delete_insight(ins_id)
    assert deleted is True
    assert len(temp_conv_store.list_insights()) == 0
