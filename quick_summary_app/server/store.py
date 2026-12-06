from typing import Any
from urllib.parse import quote

import httpx

from config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL


class QuickNoteStore:
    def __init__(self) -> None:
        self._use_supabase = bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)
        self._memory: list[dict[str, Any]] = []

    @property
    def storage_mode(self) -> str:
        return "supabase_postgres" if self._use_supabase else "memory_fallback"

    def _headers(self, prefer: str = "return=representation") -> dict[str, str]:
        h = {
            "apikey": SUPABASE_SERVICE_ROLE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
            "Content-Type": "application/json",
        }
        if prefer:
            h["Prefer"] = prefer
        return h

    def _sb(self, method: str, path: str, payload: Any = None, prefer: str = "return=representation") -> Any:
        url = f"{SUPABASE_URL}/rest/v1/{path.lstrip('/')}"
        with httpx.Client(timeout=15.0) as client:
            resp = client.request(method, url, headers=self._headers(prefer), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Supabase {method} {path} ({resp.status_code}): {resp.text[:250]}")
            return resp.json() if resp.text.strip() else None

    def list_notes(self, user_id: str) -> list[dict[str, Any]]:
        if self._use_supabase:
            rows = self._sb(
                "GET",
                f"quick_notes?user_id=eq.{quote(user_id, safe='')}&order=created_at.desc&select=*",
            )
            return list(rows or [])
        return [n for n in self._memory if n["user_id"] == user_id]

    def create_note(
        self,
        user_id: str,
        title: str,
        source_text: str,
        summary_bullets: list[str],
        todos: list[dict[str, Any]],
        tags: list[str],
    ) -> dict[str, Any]:
        payload = {
            "user_id": user_id,
            "title": title,
            "source_text": source_text[:15000],
            "summary_bullets": summary_bullets,
            "todos": todos,
            "tags": tags,
        }
        if self._use_supabase:
            rows = self._sb("POST", "quick_notes", payload=payload)
            return rows[0]

        import uuid
        from datetime import datetime, timezone

        item = {**payload, "id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat()}
        self._memory.insert(0, item)
        return item

    def update_todos(self, note_id: str, user_id: str, todos: list[dict[str, Any]]) -> dict[str, Any] | None:
        if self._use_supabase:
            rows = self._sb(
                "PATCH",
                f"quick_notes?id=eq.{quote(note_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
                payload={"todos": todos},
            )
            return rows[0] if rows else None

        for item in self._memory:
            if item["id"] == note_id and item["user_id"] == user_id:
                item["todos"] = todos
                return item
        return None

    def delete_note(self, note_id: str, user_id: str) -> bool:
        if self._use_supabase:
            rows = self._sb(
                "DELETE",
                f"quick_notes?id=eq.{quote(note_id, safe='')}&user_id=eq.{quote(user_id, safe='')}",
            )
            return bool(rows)

        before = len(self._memory)
        self._memory = [n for n in self._memory if not (n["id"] == note_id and n["user_id"] == user_id)]
        return len(self._memory) < before
