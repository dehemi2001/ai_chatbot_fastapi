from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiosqlite


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Lightweight async SQLite storage for conversations and messages."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._create_tables()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected.")
        return self._conn

    async def _create_tables(self) -> None:
        await self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                visitor_id TEXT NOT NULL,
                title TEXT NOT NULL,
                persona TEXT NOT NULL DEFAULT 'assistant',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_conversations_visitor_updated
                ON conversations(visitor_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                tokens_per_sec REAL,
                duration_sec REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages(conversation_id, id ASC);
            """
        )
        await self.conn.commit()

    async def list_conversations(self, visitor_id: str, limit: int = 50) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT c.id, c.title, c.persona, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            WHERE c.visitor_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            LIMIT ?
            """,
            (visitor_id, limit),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def create_conversation(
        self,
        visitor_id: str,
        title: str | None = None,
        persona: str = "assistant",
    ) -> dict[str, Any]:
        conv_id = uuid4().hex
        now = _utc_now()
        clean_title = (title or "New Chat").strip()[:120] or "New Chat"
        await self.conn.execute(
            """
            INSERT INTO conversations (id, visitor_id, title, persona, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conv_id, visitor_id, clean_title, persona, now, now),
        )
        await self.conn.commit()
        return {
            "id": conv_id,
            "title": clean_title,
            "persona": persona,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    async def get_conversation(
        self,
        conversation_id: str,
        visitor_id: str,
    ) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            """
            SELECT id, title, persona, created_at, updated_at
            FROM conversations
            WHERE id = ? AND visitor_id = ?
            """,
            (conversation_id, visitor_id),
        )
        row = await cursor.fetchone()
        if row is None:
            return None

        messages = await self.get_messages(conversation_id)
        data = dict(row)
        data["messages"] = messages
        return data

    async def update_conversation(
        self,
        conversation_id: str,
        visitor_id: str,
        *,
        title: str | None = None,
        persona: str | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_conversation(conversation_id, visitor_id)
        if existing is None:
            return None

        new_title = existing["title"] if title is None else title.strip()[:120]
        new_persona = existing["persona"] if persona is None else persona
        now = _utc_now()

        await self.conn.execute(
            """
            UPDATE conversations
            SET title = ?, persona = ?, updated_at = ?
            WHERE id = ? AND visitor_id = ?
            """,
            (new_title, new_persona, now, conversation_id, visitor_id),
        )
        await self.conn.commit()
        return {
            "id": conversation_id,
            "title": new_title,
            "persona": new_persona,
            "created_at": existing["created_at"],
            "updated_at": now,
            "message_count": len(existing["messages"]),
        }

    async def delete_conversation(self, conversation_id: str, visitor_id: str) -> bool:
        cursor = await self.conn.execute(
            "DELETE FROM conversations WHERE id = ? AND visitor_id = ?",
            (conversation_id, visitor_id),
        )
        await self.conn.commit()
        return cursor.rowcount > 0

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        tokens_per_sec: float | None = None,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        cursor = await self.conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, tokens_per_sec, duration_sec, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, tokens_per_sec, duration_sec, now),
        )
        await self.conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        await self.conn.commit()
        return {
            "id": cursor.lastrowid,
            "role": role,
            "content": content,
            "tokens_per_sec": tokens_per_sec,
            "duration_sec": duration_sec,
            "created_at": now,
        }

    async def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT id, role, content, tokens_per_sec, duration_sec, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def delete_last_assistant_message(self, conversation_id: str) -> bool:
        cursor = await self.conn.execute(
            """
            SELECT id, role FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (conversation_id,),
        )
        row = await cursor.fetchone()
        if row is None or row["role"] != "assistant":
            return False

        await self.conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
        await self.conn.commit()
        return True
