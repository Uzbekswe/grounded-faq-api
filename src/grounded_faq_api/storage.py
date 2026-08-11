"""Bounded SQLite storage for anonymous sessions."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from .domain import HistoryPage, Message, Session, Source


class SessionCapacityError(RuntimeError):
    """The configured active-session cap has been reached."""


def _now() -> datetime:
    return datetime.now(UTC)


class SQLiteConversationStore:
    def __init__(
        self,
        path: Path,
        ttl_hours: int,
        *,
        max_active_sessions: int = 1_000,
        max_messages_per_session: int = 100,
    ) -> None:
        self.path = path
        self.ttl = timedelta(hours=ttl_hours)
        self.max_active_sessions = max_active_sessions
        self.max_messages_per_session = max_messages_per_session
        path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    request_window_start TEXT,
                    request_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL REFERENCES sessions(token_hash) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    retrieval_query TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS messages_session_time
                    ON messages(token_hash, created_at, id);
                CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
                """
            )

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _purge_expired(self, db: sqlite3.Connection) -> None:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (_now().isoformat(),))

    def create_session(self) -> tuple[str, Session]:
        token = secrets.token_urlsafe(32)
        token_hash = self._hash(token)
        now = _now()
        session = Session(id=str(uuid4()), created_at=now, expires_at=now + self.ttl)
        with self._connect() as db:
            self._purge_expired(db)
            count = db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            if count >= self.max_active_sessions:
                raise SessionCapacityError("active session capacity reached")
            db.execute(
                "INSERT INTO sessions(token_hash, session_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (
                    token_hash,
                    session.id,
                    session.created_at.isoformat(),
                    session.expires_at.isoformat(),
                ),
            )
        return token, session

    def _find(self, token: str) -> sqlite3.Row | None:
        token_hash = self._hash(token)
        with self._connect() as db:
            self._purge_expired(db)
            row = db.execute(
                "SELECT * FROM sessions WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            if row:
                db.execute(
                    "UPDATE sessions SET expires_at = ? WHERE token_hash = ?",
                    ((_now() + self.ttl).isoformat(), token_hash),
                )
            return row

    def get_session(self, token: str) -> Session | None:
        row = self._find(token)
        if row is None:
            return None
        return Session(
            id=row["session_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=_now() + self.ttl,
        )

    def delete_session(self, token: str) -> bool:
        with self._connect() as db:
            result = db.execute("DELETE FROM sessions WHERE token_hash = ?", (self._hash(token),))
            return result.rowcount > 0

    @staticmethod
    def _decode_message(row: sqlite3.Row) -> Message:
        return Message(
            id=row["id"],
            role=row["role"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
            retrieval_query=row["retrieval_query"],
            sources=[Source.model_validate(item) for item in json.loads(row["sources_json"])],
        )

    def messages(self, token: str, limit: int) -> list[Message]:
        if self._find(token) is None:
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM messages WHERE token_hash = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                (self._hash(token), limit),
            ).fetchall()
        return [self._decode_message(row) for row in reversed(rows)]

    def history_page(self, token: str, limit: int, cursor: str | None) -> HistoryPage:
        if self._find(token) is None:
            return HistoryPage(items=[])
        token_hash = self._hash(token)
        with self._connect() as db:
            if cursor:
                pivot = db.execute(
                    "SELECT created_at, id FROM messages WHERE token_hash = ? AND id = ?",
                    (token_hash, cursor),
                ).fetchone()
                if pivot is None:
                    return HistoryPage(items=[])
                rows = db.execute(
                    """SELECT * FROM messages WHERE token_hash = ?
                    AND (created_at, id) > (?, ?) ORDER BY created_at, id LIMIT ?""",
                    (token_hash, pivot["created_at"], pivot["id"], limit + 1),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM messages WHERE token_hash = ? ORDER BY created_at, id LIMIT ?",
                    (token_hash, limit + 1),
                ).fetchall()
        has_more = len(rows) > limit
        items = [self._decode_message(row) for row in rows[:limit]]
        return HistoryPage(items=items, next_cursor=items[-1].id if has_more and items else None)

    def save_message(self, token: str, message: Message) -> bool:
        token_hash = self._hash(token)
        with self._connect() as db:
            self._purge_expired(db)
            exists = db.execute(
                "SELECT 1 FROM sessions WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            if exists is None:
                return False
            db.execute(
                """INSERT INTO messages(id, token_hash, role, content, created_at, retrieval_query, sources_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    message.id,
                    token_hash,
                    message.role,
                    message.content,
                    message.created_at.isoformat(),
                    message.retrieval_query,
                    json.dumps([item.model_dump() for item in message.sources], ensure_ascii=False),
                ),
            )
            db.execute(
                """DELETE FROM messages WHERE token_hash = ? AND id NOT IN
                (SELECT id FROM messages WHERE token_hash = ? ORDER BY created_at DESC, id DESC LIMIT ?)""",
                (token_hash, token_hash, self.max_messages_per_session),
            )
        return True

    def rate_limit_ok(self, token: str, limit: int) -> bool:
        now = _now()
        token_hash = self._hash(token)
        with self._connect() as db:
            self._purge_expired(db)
            row = db.execute(
                "SELECT request_window_start, request_count FROM sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None:
                return False
            start = (
                datetime.fromisoformat(row["request_window_start"])
                if row["request_window_start"]
                else now
            )
            count = row["request_count"] if now - start < timedelta(minutes=1) else 0
            if count >= limit:
                return False
            db.execute(
                "UPDATE sessions SET request_window_start = ?, request_count = ? WHERE token_hash = ?",
                (now.isoformat() if count == 0 else start.isoformat(), count + 1, token_hash),
            )
        return True

    def health_check(self) -> bool:
        try:
            with self._connect() as db:
                db.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False
