"""
Conversation, User Account, and Insights Persistence Store.

Provides persistent SQLite-backed storage for ResearchMate AI user accounts,
conversations, chat messages, attached documents, research results, and saved insights.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import CONVERSATION_DB_PATH


class ConversationStore:
    """Manages persistent SQLite storage for users, conversations, and research results."""

    def __init__(self, db_path: Optional[Path] = None):
        """Initialize the store and establish the SQLite schema."""
        self.db_path = Path(db_path) if db_path else CONVERSATION_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a connection with foreign keys enabled and row factory."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_column(
        self, conn: sqlite3.Connection, table_name: str, column_name: str, definition: str
    ) -> None:
        """Safely migrate an existing SQLite table by adding a column if absent."""
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({table_name})")
        existing_cols = {row["name"] for row in cursor.fetchall()}
        if column_name not in existing_cols:
            cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}")

    def _init_db(self) -> None:
        """Create necessary tables and run non-destructive migrations."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                )
                """
            )
            self._ensure_column(conn, "conversations", "user_id", "TEXT")

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_insights (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    title TEXT NOT NULL,
                    insight_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    doc_ids TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                )
                """
            )
            self._ensure_column(conn, "saved_insights", "user_id", "TEXT")

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_documents (
                    conversation_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    paper_title TEXT NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    attached_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (conversation_id, document_id),
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_results (
                    conversation_id TEXT NOT NULL,
                    result_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations TEXT,
                    document_ids TEXT NOT NULL,
                    paper_titles TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (conversation_id, result_type),
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                )
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_users_username ON users(username)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_docs ON conversation_documents(conversation_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_results ON conversation_results(conversation_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_saved_insights_user ON saved_insights(user_id)"
            )
            conn.commit()

    # -------------------------------------------------------------------------
    # User Account Operations
    # -------------------------------------------------------------------------

    def create_user(
        self,
        full_name: str,
        email: str,
        username: str,
        password_hash: str,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist a new registered user account and return safe profile fields."""
        uid = user_id or f"usr_{uuid.uuid4().hex[:12]}"
        now = datetime.utcnow().isoformat()
        clean_name = full_name.strip()
        clean_email = email.strip().lower()
        clean_username = username.strip()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO users (user_id, full_name, email, username, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uid, clean_name, clean_email, clean_username, password_hash, now),
            )
            conn.commit()

        return {
            "user_id": uid,
            "full_name": clean_name,
            "email": clean_email,
            "username": clean_username,
            "created_at": now,
        }

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a user record (excluding password_hash) by user_id."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT user_id, full_name, email, username, created_at
                FROM users
                WHERE user_id = ?
                """,
                (user_id,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        """Retrieve a user record (including password_hash for verification) by email."""
        clean_email = (email or "").strip().lower()
        if not clean_email:
            return None
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT user_id, full_name, email, username, password_hash, created_at
                FROM users
                WHERE LOWER(email) = LOWER(?)
                """,
                (clean_email,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Retrieve a user record (including password_hash for verification) by username."""
        clean_username = (username or "").strip()
        if not clean_username:
            return None
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT user_id, full_name, email, username, password_hash, created_at
                FROM users
                WHERE LOWER(username) = LOWER(?)
                """,
                (clean_username,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_user_by_identifier(self, identifier: str) -> Optional[Dict[str, Any]]:
        """Retrieve a user record by either registered email or username."""
        clean = (identifier or "").strip()
        if not clean:
            return None
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT user_id, full_name, email, username, password_hash, created_at
                FROM users
                WHERE LOWER(email) = LOWER(?) OR LOWER(username) = LOWER(?)
                LIMIT 1
                """,
                (clean, clean),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    # -------------------------------------------------------------------------
    # Conversation Operations (Scoped by user_id when provided)
    # -------------------------------------------------------------------------

    def _get_conversation_raw(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Internal lookup without user filtering to verify ownership before mutations."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, user_id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def _assert_conversation_access(
        self, conversation_id: str, user_id: Optional[str], default_title: str = "New Research Chat"
    ) -> None:
        """
        Ensure conversation_id exists and belongs to user_id (if user_id is specified).
        Raises PermissionError if conversation_id belongs to a different user or is unowned.
        """
        existing = self._get_conversation_raw(conversation_id)
        if existing is None:
            self.create_conversation(
                title=default_title,
                conversation_id=conversation_id,
                user_id=user_id,
            )
            return
        if user_id is not None and existing.get("user_id") != user_id:
            raise PermissionError("Access denied: conversation belongs to another user.")

    def create_conversation(
        self,
        title: str = "New Research Chat",
        conversation_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """Create a new conversation session owned by user_id (when specified)."""
        conv_id = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
        now = datetime.utcnow().isoformat()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, user_id, title.strip() or "New Research Chat", now, now),
            )
            conn.commit()
        return conv_id

    def list_conversations(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List conversations ordered by last updated descending (scoped to user_id when provided)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if user_id is not None:
                cursor.execute(
                    """
                    SELECT id, user_id, title, created_at, updated_at
                    FROM conversations
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                )
            else:
                cursor.execute(
                    """
                    SELECT id, user_id, title, created_at, updated_at
                    FROM conversations
                    ORDER BY updated_at DESC
                    """
                )
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def get_conversation(
        self, conversation_id: str, user_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a specific conversation record, verifying ownership when user_id is provided."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if user_id is not None:
                cursor.execute(
                    "SELECT id, user_id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, user_id),
                )
            else:
                cursor.execute(
                    "SELECT id, user_id, title, created_at, updated_at FROM conversations WHERE id = ?",
                    (conversation_id,),
                )
            row = cursor.fetchone()
            return dict(row) if row else None

    def rename_conversation(
        self, conversation_id: str, new_title: str, user_id: Optional[str] = None
    ) -> bool:
        """Rename an existing conversation (scoped to user_id when provided)."""
        now = datetime.utcnow().isoformat()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if user_id is not None:
                cursor.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (new_title.strip(), now, conversation_id, user_id),
                )
            else:
                cursor.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_title.strip(), now, conversation_id),
                )
            conn.commit()
            return cursor.rowcount > 0

    def delete_conversation(
        self, conversation_id: str, user_id: Optional[str] = None
    ) -> bool:
        """Delete a conversation and its messages/docs/results (scoped to user_id when provided)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if user_id is not None:
                cursor.execute(
                    "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, user_id),
                )
            else:
                cursor.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            conn.commit()
            return cursor.rowcount > 0

    # -------------------------------------------------------------------------
    # Message Operations
    # -------------------------------------------------------------------------

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        message_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Append a message to a conversation and update conversation timestamp with duplicate suppression."""
        default_title = content[:35] + ("..." if len(content) > 35 else "")
        self._assert_conversation_access(conversation_id, user_id, default_title=default_title)

        # Check for immediate consecutive duplicate to prevent duplicate records
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, conversation_id, role, content, citations, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at DESC, rowid DESC LIMIT 1
                """,
                (conversation_id,),
            )
            last = cursor.fetchone()
            if last and last["role"] == role and last["content"].strip() == content.strip():
                return {
                    "id": last["id"],
                    "conversation_id": last["conversation_id"],
                    "role": last["role"],
                    "content": last["content"],
                    "citations": json.loads(last["citations"]) if last["citations"] else [],
                    "created_at": last["created_at"],
                }

        msg_id = message_id or f"msg_{uuid.uuid4().hex[:12]}"
        now = datetime.utcnow().isoformat()
        citations_json = json.dumps(citations or [])

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, citations, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, role, content, citations_json, now),
            )
            # Auto-title newly started generic conversations from their first user question
            if role == "user" and not content.startswith("Uploaded ") and not content.startswith("Action: "):
                cursor.execute("SELECT title FROM conversations WHERE id = ?", (conversation_id,))
                conv_row = cursor.fetchone()
                if conv_row and conv_row["title"] in ("New Research Chat", "New Chat", "Research Chat"):
                    auto_title = content.strip()[:42] + ("..." if len(content.strip()) > 42 else "")
                    cursor.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (auto_title, now, conversation_id),
                    )
                else:
                    cursor.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?",
                        (now, conversation_id),
                    )
            else:
                cursor.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?
                    WHERE id = ?
                    """,
                    (now, conversation_id),
                )
            conn.commit()

        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "created_at": now,
        }

    def get_messages(
        self, conversation_id: str, user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve all messages for a conversation ordered chronologically."""
        if user_id is not None and not self.get_conversation(conversation_id, user_id=user_id):
            return []

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, conversation_id, role, content, citations, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            )
            rows = cursor.fetchall()
            messages = []
            for r in rows:
                item = dict(r)
                try:
                    item["citations"] = json.loads(item["citations"] or "[]")
                except Exception:
                    item["citations"] = []
                messages.append(item)
            return messages

    # -------------------------------------------------------------------------
    # Per-Conversation Document Attachment Operations
    # -------------------------------------------------------------------------

    def attach_document(
        self,
        conversation_id: str,
        document_id: str,
        paper_title: str,
        chunk_count: int = 0,
        user_id: Optional[str] = None,
    ) -> None:
        """Associate an indexed research paper strictly with a specific conversation."""
        self._assert_conversation_access(conversation_id, user_id, default_title="New Research Chat")

        now = datetime.utcnow().isoformat()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO conversation_documents (conversation_id, document_id, paper_title, chunk_count, attached_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id, document_id) DO UPDATE SET
                    paper_title = excluded.paper_title,
                    chunk_count = excluded.chunk_count
                """,
                (conversation_id, document_id, paper_title, int(chunk_count), now),
            )
            conn.commit()

    def get_conversation_documents(
        self, conversation_id: str, user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve all research papers attached to a specific conversation."""
        if user_id is not None and not self.get_conversation(conversation_id, user_id=user_id):
            return []

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT conversation_id, document_id, paper_title, chunk_count, attached_at
                FROM conversation_documents
                WHERE conversation_id = ?
                ORDER BY attached_at ASC, rowid ASC
                """,
                (conversation_id,),
            )
            return [dict(r) for r in cursor.fetchall()]

    def remove_document(
        self, conversation_id: str, document_id: str, user_id: Optional[str] = None
    ) -> bool:
        """Detach a research paper from a specific conversation."""
        if user_id is not None and not self.get_conversation(conversation_id, user_id=user_id):
            return False

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM conversation_documents WHERE conversation_id = ? AND document_id = ?",
                (conversation_id, document_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def is_document_attached_anywhere(self, document_id: str) -> bool:
        """Check whether any existing conversation still references this document."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT 1 FROM conversation_documents WHERE document_id = ? LIMIT 1",
                (document_id,),
            )
            return cursor.fetchone() is not None

    def has_any_document_attachments(self) -> bool:
        """Return True if any conversation has document attachment records."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM conversation_documents LIMIT 1")
            return cursor.fetchone() is not None

    # -------------------------------------------------------------------------
    # Per-Conversation Separate Research Result Operations
    # -------------------------------------------------------------------------

    def save_research_result(
        self,
        conversation_id: str,
        result_type: str,
        content: str,
        document_ids: List[str],
        paper_titles: Optional[List[str]] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store or replace an independent research result for a dedicated page/tab."""
        self._assert_conversation_access(conversation_id, user_id, default_title="New Research Chat")

        now = datetime.utcnow().isoformat()
        doc_ids_json = json.dumps(list(document_ids))
        titles_json = json.dumps(list(paper_titles or []))
        citations_json = json.dumps(citations or [])

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO conversation_results
                    (conversation_id, result_type, content, citations, document_ids, paper_titles, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id, result_type) DO UPDATE SET
                    content = excluded.content,
                    citations = excluded.citations,
                    document_ids = excluded.document_ids,
                    paper_titles = excluded.paper_titles,
                    updated_at = excluded.updated_at
                """,
                (conversation_id, result_type, content, citations_json, doc_ids_json, titles_json, now),
            )
            conn.commit()

        return {
            "conversation_id": conversation_id,
            "result_type": result_type,
            "content": content,
            "citations": citations or [],
            "document_ids": list(document_ids),
            "paper_titles": list(paper_titles or []),
            "updated_at": now,
        }

    def get_research_result(
        self, conversation_id: str, result_type: str, user_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a single stored research result for a conversation."""
        if user_id is not None and not self.get_conversation(conversation_id, user_id=user_id):
            return None

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT conversation_id, result_type, content, citations, document_ids, paper_titles, updated_at
                FROM conversation_results
                WHERE conversation_id = ? AND result_type = ?
                """,
                (conversation_id, result_type),
            )
            row = cursor.fetchone()
            if not row:
                return None
            item = dict(row)
            for field in ("citations", "document_ids", "paper_titles"):
                try:
                    item[field] = json.loads(item[field] or "[]")
                except Exception:
                    item[field] = []
            return item

    def get_all_research_results(
        self, conversation_id: str, user_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Retrieve all stored research results for a conversation keyed by result_type."""
        if user_id is not None and not self.get_conversation(conversation_id, user_id=user_id):
            return {}

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT conversation_id, result_type, content, citations, document_ids, paper_titles, updated_at
                FROM conversation_results
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )
            results: Dict[str, Dict[str, Any]] = {}
            for row in cursor.fetchall():
                item = dict(row)
                for field in ("citations", "document_ids", "paper_titles"):
                    try:
                        item[field] = json.loads(item[field] or "[]")
                    except Exception:
                        item[field] = []
                results[item["result_type"]] = item
            return results

    def get_or_create_fresh_empty_conversation(self, user_id: Optional[str] = None) -> str:
        """
        Return a fresh, completely empty New Research Chat conversation for the user.
        Reuses an already-empty placeholder chat (0 messages, 0 docs, 0 results)
        to avoid duplicate empty entries on repeated logins, or creates a new one.
        """
        for conv in self.list_conversations(user_id=user_id):
            cid = conv["id"]
            if (
                conv.get("title") in ("New Research Chat", "New Chat")
                and not self.get_messages(cid, user_id=user_id)
                and not self.get_conversation_documents(cid, user_id=user_id)
                and not self.get_all_research_results(cid, user_id=user_id)
            ):
                return cid
        return self.create_conversation(title="New Research Chat", user_id=user_id)

    # -------------------------------------------------------------------------
    # Saved Insights Operations
    # -------------------------------------------------------------------------

    def save_insight(
        self,
        title: str,
        insight_type: str,
        content: str,
        doc_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """Save an analysis output (summary, review, comparison, etc.) for quick reference."""
        insight_id = f"ins_{uuid.uuid4().hex[:12]}"
        now = datetime.utcnow().isoformat()
        doc_ids_str = ",".join(doc_ids or [])
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO saved_insights (id, user_id, title, insight_type, content, doc_ids, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (insight_id, user_id, title.strip(), insight_type, content, doc_ids_str, now),
            )
            conn.commit()
        return insight_id

    def list_insights(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List saved insights ordered newest first (scoped to user_id when provided)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if user_id is not None:
                cursor.execute(
                    """
                    SELECT id, user_id, title, insight_type, content, doc_ids, created_at
                    FROM saved_insights
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    """,
                    (user_id,),
                )
            else:
                cursor.execute(
                    """
                    SELECT id, user_id, title, insight_type, content, doc_ids, created_at
                    FROM saved_insights
                    ORDER BY created_at DESC
                    """
                )
            rows = cursor.fetchall()
            insights = []
            for r in rows:
                item = dict(r)
                item["doc_ids"] = [d for d in (item["doc_ids"] or "").split(",") if d]
                insights.append(item)
            return insights

    def delete_insight(self, insight_id: str, user_id: Optional[str] = None) -> bool:
        """Delete a saved insight (scoped to user_id when provided)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if user_id is not None:
                cursor.execute(
                    "DELETE FROM saved_insights WHERE id = ? AND user_id = ?",
                    (insight_id, user_id),
                )
            else:
                cursor.execute("DELETE FROM saved_insights WHERE id = ?", (insight_id,))
            conn.commit()
            return cursor.rowcount > 0
