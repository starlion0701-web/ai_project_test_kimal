import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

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


def _utc_today_start_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z")


def _utc_today_prefix() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _vec_to_pg(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.6f}" for v in vec) + "]"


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
        self._use_supabase = bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)
        if not self._use_supabase:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._init_sqlite()

    @property
    def supabase_enabled(self) -> bool:
        return self._use_supabase or bool(SUPABASE_URL and SUPABASE_ANON_KEY)

    @property
    def storage_mode(self) -> str:
        return "supabase_pgvector" if self._use_supabase else "sqlite_local"

    def _sb_headers(self, prefer: str = "return=representation") -> dict[str, str]:
        headers = {
            "apikey": SUPABASE_SERVICE_ROLE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def _sb_request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        prefer: str = "return=representation",
        timeout: float = 20.0,
    ) -> Any:
        url = f"{SUPABASE_URL}/rest/v1/{path.lstrip('/')}"
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(
                method=method,
                url=url,
                headers=self._sb_headers(prefer=prefer),
                json=payload,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Supabase {method} {path} failed ({resp.status_code}): {resp.text[:300]}")
            if not resp.text.strip():
                return None
            return resp.json()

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
        normalized = user_email.strip().lower()
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"lf_user_limits?user_email=eq.{quote(normalized, safe='')}&select=daily_ai_limit",
            )
            return int(rows[0]["daily_ai_limit"]) if rows else DEFAULT_DAILY_AI_LIMIT

        with self._connect() as conn:
            row = conn.execute(
                "SELECT daily_ai_limit FROM user_limits WHERE user_email = ?",
                (normalized,),
            ).fetchone()
            return int(row["daily_ai_limit"]) if row else DEFAULT_DAILY_AI_LIMIT

    def set_user_daily_limit(self, user_email: str, limit: int) -> dict[str, Any]:
        now = _utc_now_iso()
        normalized = user_email.strip().lower()
        safe_limit = max(1, min(1000, limit))
        if self._use_supabase:
            self._sb_request(
                "POST",
                "lf_user_limits?on_conflict=user_email",
                payload={"user_email": normalized, "daily_ai_limit": safe_limit, "updated_at": now},
                prefer="resolution=merge-duplicates,return=representation",
            )
            return {"user_email": normalized, "daily_ai_limit": safe_limit, "updated_at": now}

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_limits (user_email, daily_ai_limit, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_email) DO UPDATE SET
                    daily_ai_limit = excluded.daily_ai_limit,
                    updated_at = excluded.updated_at
                """,
                (normalized, safe_limit, now),
            )
        return {"user_email": normalized, "daily_ai_limit": safe_limit, "updated_at": now}

    def get_daily_usage_count(self, user_id: str) -> int:
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"ai_usage_logs?user_id=eq.{quote(user_id, safe='')}&created_at=gte.{quote(_utc_today_start_iso(), safe='')}&select=id",
            )
            return len(rows) if isinstance(rows, list) else 0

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
        if self._use_supabase:
            self._sb_request(
                "POST",
                "ai_usage_logs",
                payload={
                    "user_id": user_id,
                    "user_email": user_email.lower(),
                    "workspace_id": workspace_id,
                    "action_type": action_type,
                    "tokens_estimated": tokens_estimated,
                },
                prefer="return=minimal",
            )
            return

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
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"workspaces?user_id=eq.{quote(user_id, safe='')}&order=updated_at.desc&select=*",
            )
            src_rows = self._sb_request(
                "GET",
                f"sources?user_id=eq.{quote(user_id, safe='')}&select=workspace_id,source_type",
            )
            counts_by_ws: dict[str, dict[str, int]] = {}
            for sr in src_rows or []:
                wid = sr["workspace_id"]
                stype = sr["source_type"]
                counts_by_ws.setdefault(wid, {})
                counts_by_ws[wid][stype] = counts_by_ws[wid].get(stype, 0) + 1

            result = []
            for r in rows or []:
                result.append(
                    {
                        "id": r["id"],
                        "user_id": r["user_id"],
                        "title": r["title"],
                        "tags": r.get("tags") or [],
                        "status": r["status"],
                        "source_counts": counts_by_ws.get(r["id"], {}),
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                    }
                )
            return self._filter_workspace_list(result, search, tag)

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
        clean_tags = [t.strip() for t in tags if t.strip()][:8]
        if self._use_supabase:
            rows = self._sb_request(
                "POST",
                "workspaces",
                payload={
                    "user_id": user_id,
                    "user_email": user_email.lower(),
                    "title": title.strip(),
                    "tags": clean_tags,
                    "status": "source_added",
                },
            )
            row = rows[0]
            return {
                "id": row["id"],
                "user_id": row["user_id"],
                "title": row["title"],
                "tags": row.get("tags") or [],
                "status": row["status"],
                "source_counts": {},
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

        wid = str(uuid.uuid4())
        now = _utc_now_iso()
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
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"workspaces?id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&select=*",
            )
            if not rows:
                return None
            row = rows[0]
            return {
                "id": row["id"],
                "user_id": row["user_id"],
                "title": row["title"],
                "tags": row.get("tags") or [],
                "status": row["status"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "sources": self.list_sources(workspace_id, user_id),
                "quizzes": self.list_quizzes(workspace_id, user_id),
                "chat_messages": self.list_chat_messages(workspace_id, user_id),
                "outputs": self.list_outputs(workspace_id, user_id),
            }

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

    def delete_workspace(self, workspace_id: str, user_id: str) -> bool:
        if self._use_supabase:
            rows = self._sb_request(
                "DELETE",
                f"workspaces?id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
            )
            return bool(rows)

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
        now = _utc_now_iso()
        if self._use_supabase:
            src_rows = self._sb_request(
                "POST",
                "sources",
                payload={
                    "workspace_id": workspace_id,
                    "user_id": user_id,
                    "source_type": source_type,
                    "title": title,
                    "language": language,
                    "origin_url": origin_url,
                    "extracted_text": extracted_text,
                    "metadata": metadata,
                },
            )
            src = src_rows[0]
            sid = src["id"]

            batch_size = 50
            for i in range(0, len(chunks), batch_size):
                batch_payload = [
                    {
                        "workspace_id": workspace_id,
                        "source_id": sid,
                        "user_id": user_id,
                        "chunk_index": ch["chunk_index"],
                        "content": ch["content"],
                        "metadata": ch.get("metadata", {}),
                        "embedding": _vec_to_pg(ch.get("embedding", [])),
                    }
                    for ch in chunks[i : i + batch_size]
                ]
                self._sb_request("POST", "document_chunks", payload=batch_payload, prefer="return=minimal")

            self._sb_request(
                "PATCH",
                f"workspaces?id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
                payload={"updated_at": now},
                prefer="return=minimal",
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
                "created_at": src["created_at"],
            }

        sid = str(uuid.uuid4())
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
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"sources?workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&order=created_at.asc&select=*",
            )
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "source_type": r["source_type"],
                    "title": r["title"],
                    "language": r.get("language"),
                    "origin_url": r.get("origin_url"),
                    "extracted_text": r["extracted_text"],
                    "metadata": r.get("metadata") or {},
                    "created_at": r["created_at"],
                }
                for r in (rows or [])
            ]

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
        if self._use_supabase:
            rows = self._sb_request(
                "DELETE",
                f"sources?id=eq.{quote(source_id, safe='')}&workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
            )
            return bool(rows)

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
        if self._use_supabase:
            rows = self._sb_request(
                "POST",
                "rpc/match_document_chunks",
                payload={
                    "p_workspace_id": workspace_id,
                    "p_user_id": user_id,
                    "p_query_embedding": _vec_to_pg(query_embedding),
                    "p_match_count": top_k,
                },
            )
            return [
                {
                    "id": r["id"],
                    "source_id": r["source_id"],
                    "content": r["content"],
                    "metadata": r.get("metadata") or {},
                    "similarity": round(float(r.get("similarity") or 0.0), 4),
                }
                for r in (rows or [])
            ]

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
        if self._use_supabase:
            rows = self._sb_request(
                "POST",
                "quizzes",
                payload={
                    "workspace_id": workspace_id,
                    "user_id": user_id,
                    "questions": questions,
                    "submissions": [],
                },
            )
            r = rows[0]
            return {
                "id": r["id"],
                "workspace_id": r["workspace_id"],
                "questions": r.get("questions") or [],
                "submissions": r.get("submissions") or [],
                "score": r.get("score"),
                "created_at": r["created_at"],
            }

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
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"quizzes?workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&order=created_at.desc&select=*",
            )
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "questions": r.get("questions") or [],
                    "submissions": r.get("submissions") or [],
                    "score": r.get("score"),
                    "created_at": r["created_at"],
                }
                for r in (rows or [])
            ]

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
        now = _utc_now_iso()
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"quizzes?id=eq.{quote(quiz_id, safe='')}&workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&select=submissions",
            )
            if not rows:
                return None
            subs = list(rows[0].get("submissions") or [])
            subs.append(submission_result)
            self._sb_request(
                "PATCH",
                f"quizzes?id=eq.{quote(quiz_id, safe='')}",
                payload={"submissions": subs, "score": score},
                prefer="return=minimal",
            )
            self._sb_request(
                "PATCH",
                f"workspaces?id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&status=neq.til_published",
                payload={"status": "quiz_completed", "updated_at": now},
                prefer="return=minimal",
            )
            return {"id": quiz_id, "score": score, "latest_submission": submission_result}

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
                (now, workspace_id, user_id),
            )
        return {"id": quiz_id, "score": score, "latest_submission": submission_result}

    def add_chat_message(
        self,
        workspace_id: str,
        user_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        blocked: bool = False,
    ) -> dict[str, Any]:
        cites = citations or []
        if self._use_supabase:
            rows = self._sb_request(
                "POST",
                "chat_messages",
                payload={
                    "workspace_id": workspace_id,
                    "user_id": user_id,
                    "role": role,
                    "content": content,
                    "citations": cites,
                    "blocked": blocked,
                },
            )
            r = rows[0]
            return {
                "id": r["id"],
                "workspace_id": r["workspace_id"],
                "role": r["role"],
                "content": r["content"],
                "citations": r.get("citations") or [],
                "blocked": bool(r.get("blocked")),
                "created_at": r["created_at"],
            }

        mid = str(uuid.uuid4())
        now = _utc_now_iso()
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
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"chat_messages?workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&order=created_at.asc&select=*",
            )
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "citations": r.get("citations") or [],
                    "blocked": bool(r.get("blocked")),
                    "created_at": r["created_at"],
                }
                for r in (rows or [])
            ]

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
        now = _utc_now_iso()
        if self._use_supabase:
            rows = self._sb_request(
                "POST",
                "outputs",
                payload={
                    "workspace_id": workspace_id,
                    "user_id": user_id,
                    "template_type": template_type,
                    "title": title,
                    "markdown_content": markdown_content,
                },
            )
            self._sb_request(
                "PATCH",
                f"workspaces?id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
                payload={"status": "til_published", "updated_at": now},
                prefer="return=minimal",
            )
            r = rows[0]
            return {
                "id": r["id"],
                "workspace_id": r["workspace_id"],
                "template_type": r["template_type"],
                "title": r["title"],
                "markdown_content": r["markdown_content"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

        oid = str(uuid.uuid4())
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
        if self._use_supabase:
            rows = self._sb_request(
                "PATCH",
                f"outputs?id=eq.{quote(output_id, safe='')}&workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
                payload={"markdown_content": markdown_content, "updated_at": now},
            )
            return rows[0] if rows else None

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
        if self._use_supabase:
            rows = self._sb_request(
                "GET",
                f"outputs?workspace_id=eq.{quote(workspace_id, safe='')}&user_id=eq.{quote(user_id, safe='')}&order=updated_at.desc&select=*",
            )
            return list(rows or [])

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM outputs WHERE workspace_id = ? AND user_id = ? ORDER BY updated_at DESC",
                (workspace_id, user_id),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_admin_stats(self) -> dict[str, Any]:
        if self._use_supabase:
            ws_rows = self._sb_request("GET", "workspaces?select=id,user_email,user_id") or []
            src_rows = self._sb_request("GET", "sources?select=id") or []
            chunk_rows = self._sb_request("GET", "document_chunks?select=id") or []
            today_logs = (
                self._sb_request(
                    "GET",
                    f"ai_usage_logs?created_at=gte.{quote(_utc_today_start_iso(), safe='')}&select=id,user_email,user_id",
                )
                or []
            )
            limit_rows = self._sb_request("GET", "lf_user_limits?select=user_email,daily_ai_limit") or []

            limits_map = {r["user_email"].lower(): int(r["daily_ai_limit"]) for r in limit_rows}
            ws_counts: dict[str, int] = {}
            call_counts: dict[str, int] = {}
            all_emails: set[str] = set(limits_map.keys())

            for w in ws_rows:
                em = (w.get("user_email") or w.get("user_id") or "").lower()
                if em:
                    all_emails.add(em)
                    ws_counts[em] = ws_counts.get(em, 0) + 1

            for log in today_logs:
                em = (log.get("user_email") or log.get("user_id") or "").lower()
                if em:
                    all_emails.add(em)
                    call_counts[em] = call_counts.get(em, 0) + 1

            users = [
                {
                    "email": em,
                    "workspace_count": ws_counts.get(em, 0),
                    "today_calls": call_counts.get(em, 0),
                    "daily_limit": limits_map.get(em, DEFAULT_DAILY_AI_LIMIT),
                }
                for em in sorted(all_emails)
            ]
            users.sort(key=lambda u: u["today_calls"], reverse=True)

            return {
                "total_users": len(users),
                "total_workspaces": len(ws_rows),
                "total_sources": len(src_rows),
                "total_chunks": len(chunk_rows),
                "today_ai_calls": len(today_logs),
                "users": users,
            }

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
