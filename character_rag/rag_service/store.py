from __future__ import annotations

import json
import hashlib
import math
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class RagStore:
    """SQLite persistence with hard user/character isolation for memories.

    The first version intentionally uses lexical retrieval so it has no external
    dependency. The public methods are shaped to allow a vector retriever to be
    added later without changing the API or the memory access rules.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def session(self):
        connection = self.connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.session() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS characters (
                    character_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    character_id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_locator TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    evidence_level TEXT NOT NULL CHECK(evidence_level IN ('A', 'B', 'C')),
                    period TEXT,
                    topics_json TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'published',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(character_id) REFERENCES characters(character_id)
                );

                CREATE INDEX IF NOT EXISTS idx_knowledge_character_status
                ON knowledge_chunks(character_id, status);

                CREATE TABLE IF NOT EXISTS character_aliases (
                    public_character_id TEXT PRIMARY KEY,
                    knowledge_character_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(knowledge_character_id) REFERENCES characters(character_id)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                    chunk_id UNINDEXED,
                    character_id UNINDEXED,
                    searchable
                );

                CREATE TABLE IF NOT EXISTS user_memories (
                    memory_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    character_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    importance REAL NOT NULL CHECK(importance >= 0 AND importance <= 1),
                    consent INTEGER NOT NULL CHECK(consent IN (0, 1)),
                    status TEXT NOT NULL CHECK(status IN ('pending', 'active', 'deleted')),
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    source_turn_ids_json TEXT NOT NULL,
                    FOREIGN KEY(character_id) REFERENCES characters(character_id)
                );

                CREATE INDEX IF NOT EXISTS idx_memory_scope
                ON user_memories(tenant_id, character_id, user_id, status, consent);

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    memory_id UNINDEXED,
                    tenant_id UNINDEXED,
                    character_id UNINDEXED,
                    user_id UNINDEXED,
                    searchable
                );

                CREATE TABLE IF NOT EXISTS conversation_states (
                    session_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    character_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    recent_turns_json TEXT NOT NULL,
                    active_topic TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Lightweight forward-only migration for databases created before
            # memory usage signals were introduced.  Existing user data stays
            # intact and the new fields are nullable/defaulted.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(user_memories)")}
            if "last_accessed_at" not in columns:
                db.execute("ALTER TABLE user_memories ADD COLUMN last_accessed_at TEXT")
            if "access_count" not in columns:
                db.execute("ALTER TABLE user_memories ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0")

    def upsert_character(self, manifest: dict[str, Any]) -> None:
        required = {"character_id", "display_name", "version"}
        missing = required - manifest.keys()
        if missing:
            raise ValueError(f"character manifest missing: {sorted(missing)}")
        with self.session() as db:
            db.execute(
                """
                INSERT INTO characters(character_id, display_name, manifest_json, version, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(character_id) DO UPDATE SET
                    display_name=excluded.display_name,
                    manifest_json=excluded.manifest_json,
                    version=excluded.version
                """,
                (manifest["character_id"], manifest["display_name"], _json(manifest), manifest["version"], utc_now()),
            )

    def set_character_alias(self, public_character_id: str, knowledge_character_id: str) -> None:
        """Map an application character id to an imported knowledge namespace."""
        with self.session() as db:
            db.execute(
                """
                INSERT INTO character_aliases(public_character_id, knowledge_character_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(public_character_id) DO UPDATE SET
                    knowledge_character_id=excluded.knowledge_character_id,
                    updated_at=excluded.updated_at
                """,
                (public_character_id, knowledge_character_id, utc_now()),
            )

    def resolve_knowledge_character_id(self, character_id: str) -> str:
        with self.session() as db:
            row = db.execute(
                "SELECT knowledge_character_id FROM character_aliases WHERE public_character_id = ?",
                (character_id,),
            ).fetchone()
        return row["knowledge_character_id"] if row else character_id

    def get_character(self, character_id: str) -> dict[str, Any] | None:
        character_id = self.resolve_knowledge_character_id(character_id)
        with self.session() as db:
            row = db.execute("SELECT manifest_json FROM characters WHERE character_id = ?", (character_id,)).fetchone()
        return json.loads(row["manifest_json"]) if row else None

    def rebuild_search_indexes(self) -> None:
        """Rebuild FTS rows after a schema upgrade or an out-of-band import."""
        with self.session() as db:
            chunks = db.execute("SELECT * FROM knowledge_chunks WHERE status = 'published'").fetchall()
            memories = db.execute("SELECT * FROM user_memories WHERE status != 'deleted'").fetchall()
            db.execute("DELETE FROM knowledge_fts")
            db.execute("DELETE FROM memory_fts")
            for row in chunks:
                item = dict(row)
                topics = json.loads(item["topics_json"])
                searchable = " ".join([item["title"], item["text"], item["keywords"], *topics])
                db.execute(
                    "INSERT INTO knowledge_fts(chunk_id, character_id, searchable) VALUES (?, ?, ?)",
                    (item["chunk_id"], item["character_id"], searchable),
                )
            for row in memories:
                item = dict(row)
                searchable = " ".join([item["summary"], *json.loads(item["entities_json"])])
                db.execute(
                    "INSERT INTO memory_fts(memory_id, tenant_id, character_id, user_id, searchable) VALUES (?, ?, ?, ?, ?)",
                    (item["memory_id"], item["tenant_id"], item["character_id"], item["user_id"], searchable),
                )

    def add_knowledge_chunk(self, chunk: dict[str, Any]) -> str:
        required = {"character_id", "namespace", "title", "text", "source_locator", "source_type", "evidence_level"}
        missing = required - chunk.keys()
        if missing:
            raise ValueError(f"knowledge chunk missing: {sorted(missing)}")
        if chunk["evidence_level"] not in {"A", "B", "C"}:
            raise ValueError("evidence_level must be A, B, or C")
        chunk_id = chunk.get("chunk_id") or f"k_{uuid.uuid4().hex}"
        topics = chunk.get("topics", [])
        keywords = " ".join(chunk.get("keywords", []))
        with self.session() as db:
            db.execute(
                """
                INSERT INTO knowledge_chunks(
                    chunk_id, character_id, namespace, title, text, source_locator,
                    source_type, evidence_level, period, topics_json, keywords, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    title=excluded.title, text=excluded.text, source_locator=excluded.source_locator,
                    source_type=excluded.source_type, evidence_level=excluded.evidence_level,
                    period=excluded.period, topics_json=excluded.topics_json,
                    keywords=excluded.keywords, status=excluded.status
                """,
                (
                    chunk_id, chunk["character_id"], chunk["namespace"], chunk["title"], chunk["text"],
                    chunk["source_locator"], chunk["source_type"], chunk["evidence_level"], chunk.get("period"),
                    _json(topics), keywords, chunk.get("status", "published"), utc_now(),
                ),
            )
            searchable = " ".join([chunk["title"], chunk["text"], keywords, *topics])
            db.execute("DELETE FROM knowledge_fts WHERE chunk_id = ?", (chunk_id,))
            db.execute(
                "INSERT INTO knowledge_fts(chunk_id, character_id, searchable) VALUES (?, ?, ?)",
                (chunk_id, chunk["character_id"], searchable),
            )
        return chunk_id

    @staticmethod
    def _terms(query: str) -> list[str]:
        # Chinese text is not whitespace-delimited. This baseline uses complete
        # phrases plus short CJK n-grams; a production vector retriever replaces
        # this recall layer without changing the access-control layer.
        cleaned = " ".join(query.replace("，", " ").replace("。", " ").replace("？", " ").split())
        terms = {term for term in cleaned.split() if len(term) >= 2}
        for sequence in re.findall(r"[\u4e00-\u9fff]{2,}", cleaned):
            for size in range(2, min(6, len(sequence)) + 1):
                terms.update(sequence[start:start + size] for start in range(len(sequence) - size + 1))
        return sorted(terms, key=len, reverse=True) or [query.strip()]

    @staticmethod
    def _lexical_score(haystack: str, terms: list[str]) -> float:
        if not terms:
            return 0.0
        normalized = haystack.lower()
        hit_count = sum(normalized.count(term.lower()) for term in terms)
        return hit_count / len(terms)

    @staticmethod
    def _fts_query(terms: list[str]) -> str:
        # FTS terms are quoted to keep punctuation out of MATCH syntax. Longest
        # terms are more discriminative, so cap the expansion at 16 clauses.
        safe = [term.replace('"', '') for term in terms[:16] if term]
        return " OR ".join(f'"{term}"' for term in safe)

    @staticmethod
    def _age_days(iso_time: str) -> float:
        created = datetime.fromisoformat(iso_time.replace("Z", "+00:00"))
        return max(0.0, (datetime.now(timezone.utc) - created).total_seconds() / 86400)

    @staticmethod
    def _session_key(tenant_id: str, character_id: str, user_id: str, session_id: str) -> str:
        """Avoid cross-user session collisions when clients reuse a session id."""
        raw = "\x1f".join((tenant_id, character_id, user_id, session_id)).encode("utf-8")
        return "s_" + hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _normalized_summary(value: str) -> str:
        return "".join(value.lower().split())

    def search_knowledge(self, character_id: str, query: str, limit: int = 6) -> list[dict[str, Any]]:
        character_id = self.resolve_knowledge_character_id(character_id)
        terms = self._terms(query)
        with self.session() as db:
            try:
                rows = db.execute(
                    """
                    SELECT k.* FROM knowledge_fts f
                    JOIN knowledge_chunks k ON k.chunk_id = f.chunk_id
                    WHERE knowledge_fts MATCH ? AND k.character_id = ? AND k.status = 'published'
                    LIMIT 80
                    """,
                    (self._fts_query(terms), character_id),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            # A lexical fallback preserves useful behaviour for Chinese queries
            # that have no exact phrase hit in the FTS tokenizer.
            if not rows:
                rows = db.execute(
                    "SELECT * FROM knowledge_chunks WHERE character_id = ? AND status = 'published'",
                    (character_id,),
                ).fetchall()
        ranked = []
        for row in rows:
            item = dict(row)
            topics = json.loads(item.pop("topics_json"))
            title_score = self._lexical_score(item["title"], terms)
            topic_score = self._lexical_score(" ".join([item["keywords"], *topics]), terms)
            body_score = self._lexical_score(item["text"], terms)
            score = 0.50 * body_score + 0.35 * title_score + 0.15 * topic_score
            if score >= 0.025:
                item["topics"] = topics
                item["score"] = round(score, 4)
                ranked.append(item)
        ranked.sort(key=lambda item: (item["score"], item["evidence_level"] == "A"), reverse=True)
        # Do not spend the limited prompt budget on repeated excerpts from one
        # source when independent sources are available.
        selected: list[dict[str, Any]] = []
        seen_sources: set[str] = set()
        for item in ranked:
            source = item["source_locator"]
            if source in seen_sources and len(ranked) > limit:
                continue
            selected.append(item)
            seen_sources.add(source)
            if len(selected) >= limit:
                break
        return selected

    def create_memory_candidate(self, memory: dict[str, Any]) -> str:
        required = {"tenant_id", "character_id", "user_id", "memory_type", "summary"}
        missing = required - memory.keys()
        if missing:
            raise ValueError(f"memory missing: {sorted(missing)}")
        memory_id = memory.get("memory_id") or f"m_{uuid.uuid4().hex}"
        consent = bool(memory.get("consent", False))
        status = "active" if consent else "pending"
        with self.session() as db:
            normalized = self._normalized_summary(memory["summary"])
            existing_rows = db.execute(
                """
                SELECT memory_id, summary FROM user_memories
                WHERE tenant_id = ? AND character_id = ? AND user_id = ? AND status != 'deleted'
                """,
                (memory["tenant_id"], memory["character_id"], memory["user_id"]),
            ).fetchall()
            for row in existing_rows:
                if self._normalized_summary(row["summary"]) == normalized:
                    return row["memory_id"]
            db.execute(
                """
                INSERT INTO user_memories(
                    memory_id, tenant_id, character_id, user_id, memory_type, summary,
                    entities_json, importance, consent, status, created_at, expires_at, source_turn_ids_json,
                    last_accessed_at, access_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id, memory["tenant_id"], memory["character_id"], memory["user_id"], memory["memory_type"],
                    memory["summary"], _json(memory.get("entities", [])), float(memory.get("importance", 0.5)),
                    int(consent), status, utc_now(), memory.get("expires_at"), _json(memory.get("source_turn_ids", [])),
                    None, 0,
                ),
            )
            searchable = " ".join([memory["summary"], *memory.get("entities", [])])
            db.execute(
                "INSERT INTO memory_fts(memory_id, tenant_id, character_id, user_id, searchable) VALUES (?, ?, ?, ?, ?)",
                (memory_id, memory["tenant_id"], memory["character_id"], memory["user_id"], searchable),
            )
        return memory_id

    def confirm_memory(self, memory_id: str, tenant_id: str, user_id: str) -> bool:
        with self.session() as db:
            result = db.execute(
                """
                UPDATE user_memories SET consent = 1, status = 'active'
                WHERE memory_id = ? AND tenant_id = ? AND user_id = ? AND status = 'pending'
                """,
                (memory_id, tenant_id, user_id),
            )
        return result.rowcount == 1

    def delete_memory(self, memory_id: str, tenant_id: str, user_id: str) -> bool:
        with self.session() as db:
            result = db.execute(
                """
                UPDATE user_memories SET status = 'deleted'
                WHERE memory_id = ? AND tenant_id = ? AND user_id = ? AND status != 'deleted'
                """,
                (memory_id, tenant_id, user_id),
            )
            if result.rowcount == 1:
                # The summary can be personal data; a soft-deleted memory must
                # also disappear from the searchable index immediately.
                db.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
        return result.rowcount == 1

    def list_memories(self, tenant_id: str, character_id: str, user_id: str) -> list[dict[str, Any]]:
        with self.session() as db:
            rows = db.execute(
                """
                SELECT * FROM user_memories
                WHERE tenant_id = ? AND character_id = ? AND user_id = ? AND status != 'deleted'
                ORDER BY created_at DESC
                """,
                (tenant_id, character_id, user_id),
            ).fetchall()
        return [self._memory_dict(row) for row in rows]

    def search_memories(self, tenant_id: str, character_id: str, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        terms = self._terms(query)
        now = utc_now()
        with self.session() as db:
            try:
                rows = db.execute(
                    """
                    SELECT m.* FROM memory_fts f
                    JOIN user_memories m ON m.memory_id = f.memory_id
                    WHERE memory_fts MATCH ?
                        AND m.tenant_id = ? AND m.character_id = ? AND m.user_id = ?
                        AND m.consent = 1 AND m.status = 'active'
                        AND (m.expires_at IS NULL OR m.expires_at > ?)
                    LIMIT 30
                    """,
                    (self._fts_query(terms), tenant_id, character_id, user_id, now),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            if not rows:
                rows = db.execute(
                    """
                    SELECT * FROM user_memories
                    WHERE tenant_id = ? AND character_id = ? AND user_id = ?
                        AND consent = 1 AND status = 'active'
                        AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (tenant_id, character_id, user_id, now),
                ).fetchall()
        ranked = []
        for row in rows:
            item = self._memory_dict(row)
            score = self._lexical_score(" ".join([item["summary"], *item["entities"]]), terms)
            if score > 0:
                reference_time = item.get("last_accessed_at") or item["created_at"]
                recency = math.exp(-self._age_days(reference_time) / 90)
                frequency = min(1.0, math.log1p(item.get("access_count", 0)) / math.log(11))
                item["score"] = round(0.55 * score + 0.22 * item["importance"] + 0.16 * recency + 0.07 * frequency, 4)
                ranked.append(item)
        selected = sorted(ranked, key=lambda item: item["score"], reverse=True)[:limit]
        if selected:
            with self.session() as db:
                db.executemany(
                    "UPDATE user_memories SET access_count = access_count + 1, last_accessed_at = ? WHERE memory_id = ?",
                    [(now, item["memory_id"]) for item in selected],
                )
        return selected

    def update_session(self, tenant_id: str, character_id: str, user_id: str, session_id: str, user_text: str, assistant_text: str) -> None:
        scoped_session_id = self._session_key(tenant_id, character_id, user_id, session_id)
        with self.session() as db:
            existing = db.execute(
                "SELECT recent_turns_json FROM conversation_states WHERE session_id = ? AND tenant_id = ? AND character_id = ? AND user_id = ?",
                (scoped_session_id, tenant_id, character_id, user_id),
            ).fetchone()
            # Read one legacy row only from the same scope, then migrate it to
            # the scoped key on write. This preserves active conversations while
            # closing the old primary-key collision path.
            if not existing:
                existing = db.execute(
                    "SELECT recent_turns_json FROM conversation_states WHERE session_id = ? AND tenant_id = ? AND character_id = ? AND user_id = ?",
                    (session_id, tenant_id, character_id, user_id),
                ).fetchone()
            turns = json.loads(existing["recent_turns_json"]) if existing else []
            turns.extend([{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}])
            turns = turns[-12:]
            db.execute(
                """
                INSERT INTO conversation_states(session_id, tenant_id, character_id, user_id, recent_turns_json, active_topic, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    recent_turns_json=excluded.recent_turns_json,
                    updated_at=excluded.updated_at
                """,
                (scoped_session_id, tenant_id, character_id, user_id, _json(turns), None, utc_now()),
            )

    def get_session_turns(self, tenant_id: str, character_id: str, user_id: str, session_id: str) -> list[dict[str, str]]:
        scoped_session_id = self._session_key(tenant_id, character_id, user_id, session_id)
        with self.session() as db:
            row = db.execute(
                """
                SELECT recent_turns_json FROM conversation_states
                WHERE session_id = ? AND tenant_id = ? AND character_id = ? AND user_id = ?
                """,
                (scoped_session_id, tenant_id, character_id, user_id),
            ).fetchone()
            if not row:
                row = db.execute(
                    """
                    SELECT recent_turns_json FROM conversation_states
                    WHERE session_id = ? AND tenant_id = ? AND character_id = ? AND user_id = ?
                    """,
                    (session_id, tenant_id, character_id, user_id),
                ).fetchone()
        return json.loads(row["recent_turns_json"]) if row else []

    @staticmethod
    def _memory_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["entities"] = json.loads(item.pop("entities_json"))
        item["source_turn_ids"] = json.loads(item.pop("source_turn_ids_json"))
        item["consent"] = bool(item["consent"])
        return item
