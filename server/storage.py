import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from config import (
    DEFAULT_DAILY_AI_LIMIT,
    SQLITE_DB_PATH,
    SUPABASE_ANON_KEY,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_today_prefix() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LearnFlowRepository:
    def __init__(self, db_path: str = SQLITE_DB_PATH) -> None:
        self.db_path = db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    @property
    def supabase_enabled(self) -> bool:
        return bool(SUPABASE_URL and (SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY))

    def _can_use_supabase_for_request(self, access_token: str | None) -> bool:
        if not SUPABASE_URL:
            return False
        if SUPABASE_SERVICE_ROLE_KEY:
            return True
        return bool(access_token and SUPABASE_ANON_KEY)

    def _sb_headers(self, access_token: str | None) -> dict[str, str]:
        api_key = SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY
        bearer = access_token or SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY
        return {
            "apikey": api_key,
            "Authorization": f"Bearer {bearer}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_limits (
                    user_email TEXT PRIMARY KEY,
                    daily_ai_limit INTEGER NOT NULL DEFAULT 20,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    title TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'source_added',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    language TEXT,
                    origin_url TEXT,
                    extracted_text TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    embedding TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quizzes (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    questions TEXT NOT NULL DEFAULT '[]',
                    submissions TEXT NOT NULL DEFAULT '[]',
                    score INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations TEXT NOT NULL DEFAULT '[]',
                    blocked INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS outputs (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    template_type TEXT NOT NULL DEFAULT 'til',
                    title TEXT NOT NULL,
                    markdown_content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ai_usage_logs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    workspace_id TEXT,
                    action_type TEXT NOT NULL,
                    tokens_estimated INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def get_user_daily_limit(self, user_email: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT daily_ai_limit FROM user_limits WHERE user_email = ?",
                (user_email.lower(),),
            ).fetchone()
            return int(row["daily_ai_limit"]) if row else DEFAULT_DAILY_AI_LIMIT

    def set_user_daily_limit(self, user_email: str, limit: int) -> dict[str, Any]:
        now = _utc_now_iso()
        normalized = user_email.strip().lower()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_limits (user_email, daily_ai_limit, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_email) DO UPDATE SET
                    daily_ai_limit = excluded.daily_ai_limit,
                    updated_at = excluded.updated_at
                """,
                (normalized, max(1, min(1000, limit)), now),
            )
        return {"user_email": normalized, "daily_ai_limit": max(1, min(1000, limit)), "updated_at": now}

    def get_daily_usage_count(self, user_id: str) -> int:
        prefix = _utc_today_prefix() + "%"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM ai_usage_logs WHERE user_id = ? AND created_at LIKE ?",
                (user_id, prefix),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def log_ai_usage(
        self,
        user_id: str,
        user_email: str,
        action_type: str,
        workspace_id: str | None = None,
        tokens_estimated: int = 0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_usage_logs (id, user_id, user_email, workspace_id, action_type, tokens_estimated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), user_id, user_email.lower(), workspace_id, action_type, tokens_estimated, _utc_now_iso()),
            )

    def list_workspaces(
        self, user_id: str, search: str = "", tag: str = "", access_token: str | None = None
    ) -> list[dict[str, Any]]:
        if self._can_use_supabase_for_request(access_token):
            try:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.get(
                        f"{SUPABASE_URL}/rest/v1/workspaces?user_id=eq.{user_id}&order=updated_at.desc",
                        headers=self._sb_headers(access_token),
                    )
                    if resp.status_code == 200:
                        items = resp.json()
                        return self._filter_workspace_list(items, search, tag)
            except Exception:
                pass

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
            result = []
            for r in rows:
                src_rows = conn.execute(
                    "SELECT source_type, COUNT(*) AS cnt FROM sources WHERE workspace_id = ? GROUP BY source_type",
                    (r["id"],),
                ).fetchall()
                counts = {sr["source_type"]: sr["cnt"] for sr in src_rows}
                result.append(
                    {
                        "id": r["id"],
                        "user_id": r["user_id"],
                        "title": r["title"],
                        "tags": json.loads(r["tags"]),
                        "status": r["status"],
                        "source_counts": counts,
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                    }
                )
            return self._filter_workspace_list(result, search, tag)

    @staticmethod
    def _filter_workspace_list(items: list[dict[str, Any]], search: str, tag: str) -> list[dict[str, Any]]:
        filtered = items
        if search.strip():
            q = search.strip().lower()
            filtered = [
                w
                for w in filtered
                if q in w.get("title", "").lower()
                or any(q in t.lower() for t in w.get("tags", []))
            ]
        if tag.strip() and tag.strip() != "전체":
            t_low = tag.strip().lower()
            filtered = [
                w for w in filtered if any(t.lower() == t_low for t in w.get("tags", []))
            ]
        return filtered

    def create_workspace(
        self, user_id: str, user_email: str, title: str, tags: list[str]
    ) -> dict[str, Any]:
        wid = str(uuid.uuid4())
        now = _utc_now_iso()
        clean_tags = [t.strip() for t in tags if t.strip()][:8]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (id, user_id, user_email, title, tags, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'source_added', ?, ?)
                """,
                (wid, user_id, user_email.lower(), title.strip(), json.dumps(clean_tags, ensure_ascii=False), now, now),
            )
        return {
            "id": wid,
            "user_id": user_id,
            "title": title.strip(),
            "tags": clean_tags,
            "status": "source_added",
            "source_counts": {},
            "created_at": now,
            "updated_at": now,
        }

    def get_workspace(self, workspace_id: str, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = ? AND user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "user_id": row["user_id"],
                "title": row["title"],
                "tags": json.loads(row["tags"]),
                "status": row["status"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "sources": self.list_sources(workspace_id, user_id),
                "quizzes": self.list_quizzes(workspace_id, user_id),
                "chat_messages": self.list_chat_messages(workspace_id, user_id),
                "outputs": self.list_outputs(workspace_id, user_id),
            }

    def update_workspace_status(self, workspace_id: str, user_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE workspaces SET status = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (status, _utc_now_iso(), workspace_id, user_id),
            )

    def delete_workspace(self, workspace_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM workspaces WHERE id = ? AND user_id = ?",
                (workspace_id, user_id),
            )
            return cur.rowcount > 0

    def add_source_with_chunks(
        self,
        workspace_id: str,
        user_id: str,
        source_type: str,
        title: str,
        extracted_text: str,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
        language: str | None = None,
        origin_url: str | None = None,
    ) -> dict[str, Any]:
        sid = str(uuid.uuid4())
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sources (id, workspace_id, user_id, source_type, title, language, origin_url, extracted_text, metadata, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    workspace_id,
                    user_id,
                    source_type,
                    title,
                    language,
                    origin_url,
                    extracted_text,
                    json.dumps(metadata, ensure_ascii=False),
                    now,
                ),
            )
            for ch in chunks:
                conn.execute(
                    """
                    INSERT INTO document_chunks (id, workspace_id, source_id, user_id, chunk_index, content, metadata, embedding, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        workspace_id,
                        sid,
                        user_id,
                        ch["chunk_index"],
                        ch["content"],
                        json.dumps(ch.get("metadata", {}), ensure_ascii=False),
                        json.dumps(ch.get("embedding", [])),
                        now,
                    ),
                )
            conn.execute(
                "UPDATE workspaces SET updated_at = ? WHERE id = ? AND user_id = ?",
                (now, workspace_id, user_id),
            )
        return {
            "id": sid,
            "workspace_id": workspace_id,
            "source_type": source_type,
            "title": title,
            "language": language,
            "origin_url": origin_url,
            "extracted_text": extracted_text,
            "metadata": metadata,
            "chunk_count": len(chunks),
            "created_at": now,
        }

    def list_sources(self, workspace_id: str, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sources WHERE workspace_id = ? AND user_id = ? ORDER BY created_at ASC",
                (workspace_id, user_id),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "source_type": r["source_type"],
                    "title": r["title"],
                    "language": r["language"],
                    "origin_url": r["origin_url"],
                    "extracted_text": r["extracted_text"],
                    "metadata": json.loads(r["metadata"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def delete_source(self, workspace_id: str, source_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sources WHERE id = ? AND workspace_id = ? AND user_id = ?",
                (source_id, workspace_id, user_id),
            )
            return cur.rowcount > 0

    def search_chunks(
        self,
        workspace_id: str,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM document_chunks WHERE workspace_id = ? AND user_id = ?",
                (workspace_id, user_id),
            ).fetchall()

        scored: list[dict[str, Any]] = []
        for r in rows:
            emb = json.loads(r["embedding"])
            sim = _cosine_similarity(query_embedding, emb)
            scored.append(
                {
                    "id": r["id"],
                    "source_id": r["source_id"],
                    "content": r["content"],
                    "metadata": json.loads(r["metadata"]),
                    "similarity": round(sim, 4),
                }
            )
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]

    def save_quiz(self, workspace_id: str, user_id: str, questions: list[dict[str, Any]]) -> dict[str, Any]:
        qid = str(uuid.uuid4())
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO quizzes (id, workspace_id, user_id, questions, submissions, created_at) VALUES (?, ?, ?, ?, '[]', ?)",
                (qid, workspace_id, user_id, json.dumps(questions, ensure_ascii=False), now),
            )
        return {
            "id": qid,
            "workspace_id": workspace_id,
            "questions": questions,
            "submissions": [],
            "score": None,
            "created_at": now,
        }

    def list_quizzes(self, workspace_id: str, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM quizzes WHERE workspace_id = ? AND user_id = ? ORDER BY created_at DESC",
                (workspace_id, user_id),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "questions": json.loads(r["questions"]),
                    "submissions": json.loads(r["submissions"]),
                    "score": r["score"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def update_quiz_submission(
        self, quiz_id: str, workspace_id: str, user_id: str, submission_result: dict[str, Any], score: int
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM quizzes WHERE id = ? AND workspace_id = ? AND user_id = ?",
                (quiz_id, workspace_id, user_id),
            ).fetchone()
            if not row:
                return None
            subs = json.loads(row["submissions"])
            subs.append(submission_result)
            conn.execute(
                "UPDATE quizzes SET submissions = ?, score = ? WHERE id = ?",
                (json.dumps(subs, ensure_ascii=False), score, quiz_id),
            )
            conn.execute(
                "UPDATE workspaces SET status = CASE WHEN status = 'til_published' THEN status ELSE 'quiz_completed' END, updated_at = ? WHERE id = ? AND user_id = ?",
                (_utc_now_iso(), workspace_id, user_id),
            )
        return {
            "id": quiz_id,
            "score": score,
            "latest_submission": submission_result,
        }

    def add_chat_message(
        self,
        workspace_id: str,
        user_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        blocked: bool = False,
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        now = _utc_now_iso()
        cites = citations or []
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (id, workspace_id, user_id, role, content, citations, blocked, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, workspace_id, user_id, role, content, json.dumps(cites, ensure_ascii=False), int(blocked), now),
            )
        return {
            "id": mid,
            "workspace_id": workspace_id,
            "role": role,
            "content": content,
            "citations": cites,
            "blocked": blocked,
            "created_at": now,
        }

    def list_chat_messages(self, workspace_id: str, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE workspace_id = ? AND user_id = ? ORDER BY created_at ASC",
                (workspace_id, user_id),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "citations": json.loads(r["citations"]),
                    "blocked": bool(r["blocked"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def save_output(
        self,
        workspace_id: str,
        user_id: str,
        template_type: str,
        title: str,
        markdown_content: str,
    ) -> dict[str, Any]:
        oid = str(uuid.uuid4())
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO outputs (id, workspace_id, user_id, template_type, title, markdown_content, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (oid, workspace_id, user_id, template_type, title, markdown_content, now, now),
            )
            conn.execute(
                "UPDATE workspaces SET status = 'til_published', updated_at = ? WHERE id = ? AND user_id = ?",
                (now, workspace_id, user_id),
            )
        return {
            "id": oid,
            "workspace_id": workspace_id,
            "template_type": template_type,
            "title": title,
            "markdown_content": markdown_content,
            "created_at": now,
            "updated_at": now,
        }

    def update_output(
        self, output_id: str, workspace_id: str, user_id: str, markdown_content: str
    ) -> dict[str, Any] | None:
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE outputs SET markdown_content = ?, updated_at = ? WHERE id = ? AND workspace_id = ? AND user_id = ?",
                (markdown_content, now, output_id, workspace_id, user_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM outputs WHERE id = ?", (output_id,)).fetchone()
            return dict(row) if row else None

    def list_outputs(self, workspace_id: str, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM outputs WHERE workspace_id = ? AND user_id = ? ORDER BY updated_at DESC",
                (workspace_id, user_id),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_admin_stats(self) -> dict[str, Any]:
        today_prefix = _utc_today_prefix() + "%"
        with self._connect() as conn:
            total_workspaces = conn.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0]
            total_sources = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            today_ai_calls = conn.execute(
                "SELECT COUNT(*) FROM ai_usage_logs WHERE created_at LIKE ?", (today_prefix,)
            ).fetchone()[0]
            user_rows = conn.execute(
                """
                SELECT u.user_email,
                       COUNT(DISTINCT w.id) AS workspace_count,
                       (SELECT COUNT(*) FROM ai_usage_logs l WHERE l.user_email = u.user_email AND l.created_at LIKE ?) AS today_calls,
                       COALESCE((SELECT ul.daily_ai_limit FROM user_limits ul WHERE ul.user_email = u.user_email), ?) AS daily_limit
                FROM (
                    SELECT DISTINCT user_email FROM workspaces
                    UNION
                    SELECT DISTINCT user_email FROM ai_usage_logs
                    UNION
                    SELECT DISTINCT user_email FROM user_limits
                ) u
                LEFT JOIN workspaces w ON w.user_email = u.user_email
                GROUP BY u.user_email
                ORDER BY today_calls DESC
                """,
                (today_prefix, DEFAULT_DAILY_AI_LIMIT),
            ).fetchall()

            users = [
                {
                    "email": r["user_email"],
                    "workspace_count": r["workspace_count"],
                    "today_calls": r["today_calls"],
                    "daily_limit": r["daily_limit"],
                }
                for r in user_rows
            ]

            return {
                "total_users": len(users),
                "total_workspaces": total_workspaces,
                "total_sources": total_sources,
                "total_chunks": total_chunks,
                "today_ai_calls": today_ai_calls,
                "users": users,
            }
