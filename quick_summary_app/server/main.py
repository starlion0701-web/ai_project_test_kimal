from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ai_service import extract_file_text, summarize_and_extract
from config import APP_NAME, APP_VERSION, GAS_CORS_ORIGINS, GEMINI_API_KEY, MAX_UPLOAD_BYTES, PORT
from store import QuickNoteStore

app = FastAPI(title=APP_NAME, version=APP_VERSION)
store = QuickNoteStore()

app.add_middleware(
    CORSMiddleware,
    allow_origins=GAS_CORS_ORIGINS,
    allow_origin_regex=r"^https://.*\.googleusercontent\.com$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SummarizeTextRequest(BaseModel):
    title: str = Field(default="", max_length=80)
    text: str = Field(..., min_length=5, max_length=30000)


class UpdateTodosRequest(BaseModel):
    todos: list[dict[str, Any]] = Field(default_factory=list)


def _uid(x_user_email: str | None) -> str:
    return (x_user_email or "guest@quicknote.local").strip().lower()


def _ok(data: Any = None, message: str = "success") -> dict[str, Any]:
    return {"ok": True, "message": message, "data": data}


@app.get("/")
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "status": "ok",
        "service": APP_NAME,
        "version": APP_VERSION,
        "gemini_api_configured": bool(GEMINI_API_KEY),
        "storage_mode": store.storage_mode,
    }


@app.get("/api/notes")
def list_notes(x_user_email: str | None = Header(default=None)) -> dict[str, Any]:
    return _ok(store.list_notes(_uid(x_user_email)))


@app.post("/api/notes/summarize")
def summarize_text(
    body: SummarizeTextRequest,
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    user_id = _uid(x_user_email)
    try:
        result = summarize_and_extract(body.text, custom_title=body.title)
        saved = store.create_note(
            user_id=user_id,
            title=result["title"],
            source_text=body.text,
            summary_bullets=result["summary_bullets"],
            todos=result["todos"],
            tags=result["tags"],
        )
        return _ok(saved, "AI 요약 및 할 일 추출이 완료되었습니다.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI 요약 실패: {exc}") from exc


@app.post("/api/notes/upload")
async def summarize_file(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    password: str = Form(default=""),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    user_id = _uid(x_user_email)
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="업로드된 파일이 비어 있습니다.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="파일 크기는 최대 20MB 이하만 허용됩니다.")

    try:
        extracted = extract_file_text(raw, file.filename or "note.txt", password=password)
        result = summarize_and_extract(extracted, custom_title=title or (file.filename or ""))
        saved = store.create_note(
            user_id=user_id,
            title=result["title"],
            source_text=extracted,
            summary_bullets=result["summary_bullets"],
            todos=result["todos"],
            tags=result["tags"],
        )
        return _ok(saved, "파일 분석 및 AI 요약이 완료되었습니다.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"파일 분석 실패: {exc}") from exc


@app.patch("/api/notes/{note_id}/todos")
def toggle_todos(
    note_id: str,
    body: UpdateTodosRequest,
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    updated = store.update_todos(note_id, _uid(x_user_email), body.todos)
    if not updated:
        raise HTTPException(status_code=404, detail="노트를 찾을 수 없습니다.")
    return _ok(updated, "할 일 상태가 저장되었습니다.")


@app.delete("/api/notes/{note_id}")
def delete_note(note_id: str, x_user_email: str | None = Header(default=None)) -> dict[str, Any]:
    if not store.delete_note(note_id, _uid(x_user_email)):
        raise HTTPException(status_code=404, detail="삭제할 노트를 찾을 수 없습니다.")
    return _ok({"deleted": True}, "노트가 삭제되었습니다.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=PORT)
