import base64
import json
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import (
    ALLOWED_MIME_TYPES,
    APP_NAME,
    APP_VERSION,
    GAS_CORS_ORIGINS,
    GEMINI_API_KEY,
    MAX_PDF_SIZE_BYTES,
    PORT,
    is_admin_email,
)
from gemini_service import (
    embed_text,
    embed_texts,
    extract_text_from_pdf_with_gemini,
    generate_output_markdown,
    generate_quiz_questions,
    generate_rag_answer,
    generate_suggested_questions,
    stream_output_markdown,
)
from parser import (
    ParsingError,
    chunk_segments,
    parse_code_snippet,
    parse_pdf_bytes,
    scrape_article_url,
)
from storage import LearnFlowRepository

app = FastAPI(title=APP_NAME, version=APP_VERSION)
repo = LearnFlowRepository()

app.add_middleware(
    CORSMiddleware,
    allow_origins=GAS_CORS_ORIGINS,
    allow_origin_regex=r"^https://.*\.googleusercontent\.com$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WorkspaceCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    tags: list[str] = Field(default_factory=list)


class CodeSourceRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=140)
    language: str = Field(default="python", max_length=40)
    code: str = Field(..., min_length=1)


class PdfBase64SourceRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=180)
    mime_type: str = Field(default="application/pdf")
    content_base64: str = Field(..., min_length=1)


class UrlSourceRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)


class QuizGenerateRequest(BaseModel):
    num_questions: int = Field(default=5, ge=3, le=10)


class QuizSubmitRequest(BaseModel):
    answers: dict[str, str] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class OutputGenerateRequest(BaseModel):
    template_type: str = Field(default="til", pattern="^(til|interview_qa)$")


class OutputUpdateRequest(BaseModel):
    markdown_content: str = Field(..., min_length=1)


class AdminLimitUpdateRequest(BaseModel):
    user_email: str = Field(..., min_length=3, max_length=200)
    daily_ai_limit: int = Field(..., ge=1, le=1000)


def _ok(data: Any = None, message: str = "success") -> dict[str, Any]:
    return {"ok": True, "message": message, "data": data}


def _resolve_user(
    x_user_id: str | None,
    x_user_email: str | None,
) -> tuple[str, str]:
    email = (x_user_email or "guest@learnflow.local").strip().lower()
    uid = (x_user_id or email).strip()
    return uid, email


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _enforce_rate_limit(user_id: str, user_email: str) -> None:
    used = repo.get_daily_usage_count(user_id)
    limit = repo.get_user_daily_limit(user_email)
    if used >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"일일 AI 요청 한도({limit}회)를 초과했습니다. 내일 다시 시도하거나 관리자에게 한도 조정을 요청하세요.",
        )


def _require_admin(user_email: str) -> None:
    if not is_admin_email(user_email):
        raise HTTPException(
            status_code=403,
            detail="관리자 권한이 없습니다. ADMIN_EMAILS에 등록된 계정만 접근할 수 있습니다.",
        )


def _build_sources_context(workspace: dict[str, Any]) -> str:
    sources = workspace.get("sources", [])
    if not sources:
        return ""
    parts = []
    for s in sources:
        header = f"=== [{s['source_type'].upper()}] {s['title']} ==="
        parts.append(f"{header}\n{s['extracted_text']}")
    return "\n\n".join(parts)


def _build_quiz_summary(workspace: dict[str, Any]) -> str:
    quizzes = workspace.get("quizzes", [])
    if not quizzes:
        return "퀴즈 이력 없음"
    latest = quizzes[0]
    return f"최근 퀴즈 점수: {latest.get('score')} / {len(latest.get('questions', []))}"


def _build_chat_summary(workspace: dict[str, Any]) -> str:
    msgs = [m for m in workspace.get("chat_messages", []) if not m.get("blocked")]
    if not msgs:
        return "Q&A 이력 없음"
    return "\n".join(f"{m['role']}: {m['content'][:250]}" for m in msgs[-6:])


@app.get("/")
@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "ok": True,
        "status": "ok",
        "service": APP_NAME,
        "version": APP_VERSION,
        "gemini_api_configured": bool(GEMINI_API_KEY),
        "supabase_configured": repo.supabase_enabled,
    }


@app.get("/api/me")
def get_me(
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    return _ok(
        {
            "user_id": uid,
            "email": email,
            "is_admin": is_admin_email(email),
            "daily_usage": repo.get_daily_usage_count(uid),
            "daily_limit": repo.get_user_daily_limit(email),
        }
    )


@app.get("/api/workspaces")
def list_workspaces(
    search: str = Query(default=""),
    tag: str = Query(default=""),
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, _ = _resolve_user(x_user_id, x_user_email)
    items = repo.list_workspaces(uid, search=search, tag=tag, access_token=_extract_bearer(authorization))
    return _ok(items)


@app.post("/api/workspaces")
def create_workspace(
    body: WorkspaceCreateRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.create_workspace(uid, email, body.title, body.tags)
    return _ok(ws, "워크스페이스가 생성되었습니다.")


@app.get("/api/workspaces/{workspace_id}")
def get_workspace(
    workspace_id: str,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, _ = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")
    ctx = _build_sources_context(ws)
    ws["suggested_questions"] = generate_suggested_questions(ctx) if ctx else []
    return _ok(ws)


@app.delete("/api/workspaces/{workspace_id}")
def delete_workspace(
    workspace_id: str,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, _ = _resolve_user(x_user_id, x_user_email)
    deleted = repo.delete_workspace(workspace_id, uid)
    if not deleted:
        raise HTTPException(status_code=404, detail="삭제할 워크스페이스를 찾을 수 없습니다.")
    return _ok({"deleted": True}, "워크스페이스가 삭제되었습니다.")


def _embed_and_store_source(
    workspace_id: str,
    uid: str,
    email: str,
    source_type: str,
    title: str,
    full_text: str,
    segments: list[dict[str, Any]],
    metadata: dict[str, Any],
    language: str | None = None,
    origin_url: str | None = None,
) -> dict[str, Any]:
    chunks = chunk_segments(segments)
    vectors = embed_texts([ch["content"] for ch in chunks])
    for ch, vec in zip(chunks, vectors):
        ch["embedding"] = vec

    saved = repo.add_source_with_chunks(
        workspace_id=workspace_id,
        user_id=uid,
        source_type=source_type,
        title=title,
        extracted_text=full_text,
        metadata=metadata,
        chunks=chunks,
        language=language,
        origin_url=origin_url,
    )
    repo.log_ai_usage(uid, email, "embed", workspace_id=workspace_id, tokens_estimated=len(full_text) // 4)
    return saved


def _parse_pdf_with_ocr_fallback(raw: bytes, filename: str) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    try:
        full_text, segments, meta = parse_pdf_bytes(raw, filename)
    except ParsingError as exc:
        print(f"[PDF Parse Warning] pypdf failed for {filename}: {exc}")
        ocr_text = extract_text_from_pdf_with_gemini(raw, filename)
        if not ocr_text:
            raise
        meta = {"ocr_used": True, "size_bytes": len(raw)}
        segments = [
            {
                "text": ocr_text,
                "metadata": {
                    "source_type": "pdf",
                    "source_title": filename,
                    "page": 1,
                    "citation": f"{filename} (OCR)",
                },
            }
        ]
        return ocr_text, segments, meta

    if meta.get("needs_ocr") or not full_text:
        print(f"[PDF Parse Info] Empty text from pypdf for {filename}, trying Gemini multimodal OCR...")
        ocr_text = extract_text_from_pdf_with_gemini(raw, filename)
        if not ocr_text:
            raise ParsingError("PDF에서 추출 가능한 텍스트가 없습니다. (암호화되었거나 텍스트가 없는 PDF입니다.)")
        meta["ocr_used"] = True
        segments = [
            {
                "text": ocr_text,
                "metadata": {
                    "source_type": "pdf",
                    "source_title": filename,
                    "page": 1,
                    "citation": f"{filename} (OCR)",
                },
            }
        ]
        return ocr_text, segments, meta

    return full_text, segments, meta


@app.post("/api/workspaces/{workspace_id}/sources/pdf")
async def upload_pdf_multipart(
    workspace_id: str,
    file: UploadFile = File(...),
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    filename = file.filename or "document.pdf"
    if (
        file.content_type
        and file.content_type not in ALLOWED_MIME_TYPES
        and not filename.lower().endswith(".pdf")
    ):
        raise HTTPException(status_code=400, detail="허용되지 않은 파일 형식입니다. (PDF만 업로드 가능)")

    raw = await file.read()
    if len(raw) > MAX_PDF_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="파일 크기는 최대 20MB 이하만 허용됩니다.")

    try:
        full_text, segments, meta = _parse_pdf_with_ocr_fallback(raw, filename)
    except ParsingError as exc:
        print(f"[PDF Upload 400] {filename}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = _embed_and_store_source(
        workspace_id, uid, email, "pdf", filename, full_text, segments, meta
    )
    return _ok(saved, "PDF 파싱 및 벡터 임베딩이 완료되었습니다.")


@app.post("/api/workspaces/{workspace_id}/sources/pdf-base64")
def upload_pdf_base64(
    workspace_id: str,
    body: PdfBase64SourceRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    if (
        body.mime_type
        and body.mime_type not in ALLOWED_MIME_TYPES
        and not body.filename.lower().endswith(".pdf")
    ):
        raise HTTPException(status_code=400, detail="허용되지 않은 MIME 형식입니다.")

    try:
        raw = base64.b64decode(body.content_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="유효하지 않은 Base64 PDF 데이터입니다.") from exc

    try:
        full_text, segments, meta = _parse_pdf_with_ocr_fallback(raw, body.filename)
    except ParsingError as exc:
        print(f"[PDF Base64 400] {body.filename}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = _embed_and_store_source(
        workspace_id, uid, email, "pdf", body.filename, full_text, segments, meta
    )
    return _ok(saved, "PDF 파싱 및 벡터 임베딩이 완료되었습니다.")


@app.post("/api/workspaces/{workspace_id}/sources/code")
def add_code_source(
    workspace_id: str,
    body: CodeSourceRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    try:
        full_text, segments, meta = parse_code_snippet(body.code, body.title, body.language)
    except ParsingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = _embed_and_store_source(
        workspace_id,
        uid,
        email,
        "code",
        body.title,
        full_text,
        segments,
        meta,
        language=body.language,
    )
    return _ok(saved, "코드 스니펫 저장 및 벡터 임베딩이 완료되었습니다.")


@app.post("/api/workspaces/{workspace_id}/sources/url")
def add_url_source(
    workspace_id: str,
    body: UrlSourceRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    try:
        title, full_text, segments, meta = scrape_article_url(body.url)
    except ParsingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = _embed_and_store_source(
        workspace_id,
        uid,
        email,
        "url",
        title,
        full_text,
        segments,
        meta,
        origin_url=body.url,
    )
    return _ok(saved, "기술 아티클 스크래핑 및 벡터 임베딩이 완료되었습니다.")


@app.delete("/api/workspaces/{workspace_id}/sources/{source_id}")
def remove_source(
    workspace_id: str,
    source_id: str,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, _ = _resolve_user(x_user_id, x_user_email)
    if not repo.delete_source(workspace_id, source_id, uid):
        raise HTTPException(status_code=404, detail="소스를 찾을 수 없습니다.")
    return _ok({"deleted": True})


@app.post("/api/workspaces/{workspace_id}/quizzes/generate")
def create_quiz(
    workspace_id: str,
    body: QuizGenerateRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    ctx = _build_sources_context(ws)
    if not ctx:
        raise HTTPException(status_code=400, detail="퀴즈를 생성하려면 먼저 학습 소스를 1개 이상 등록해 주세요.")

    _enforce_rate_limit(uid, email)
    try:
        questions = generate_quiz_questions(ctx, num_questions=body.num_questions)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"퀴즈 생성 실패: {exc}") from exc

    quiz = repo.save_quiz(workspace_id, uid, questions)
    repo.log_ai_usage(uid, email, "quiz", workspace_id=workspace_id, tokens_estimated=len(ctx) // 4)
    return _ok(quiz, "AI 자동 퀴즈가 생성되었습니다.")


@app.post("/api/workspaces/{workspace_id}/quizzes/{quiz_id}/submit")
def submit_quiz(
    workspace_id: str,
    quiz_id: str,
    body: QuizSubmitRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, _ = _resolve_user(x_user_id, x_user_email)
    quizzes = repo.list_quizzes(workspace_id, uid)
    target = next((q for q in quizzes if q["id"] == quiz_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="퀴즈를 찾을 수 없습니다.")

    results = []
    correct_count = 0
    wrong_ids = []

    for q in target["questions"]:
        qid_str = str(q.get("id"))
        user_ans = (body.answers.get(qid_str) or "").strip()
        expected = str(q.get("answer") or "").strip()
        is_correct = user_ans.lower() == expected.lower() and bool(expected)
        if is_correct:
            correct_count += 1
        else:
            wrong_ids.append(qid_str)
        results.append(
            {
                "id": q.get("id"),
                "user_answer": user_ans,
                "correct_answer": expected,
                "is_correct": is_correct,
                "explanation": q.get("explanation", ""),
                "citation": q.get("citation", ""),
            }
        )

    submission_payload = {
        "total": len(target["questions"]),
        "correct": correct_count,
        "wrong_ids": wrong_ids,
        "results": results,
    }
    updated = repo.update_quiz_submission(quiz_id, workspace_id, uid, submission_payload, correct_count)
    return _ok(updated, "채점이 완료되었습니다.")


@app.post("/api/workspaces/{workspace_id}/chat")
def rag_chat(
    workspace_id: str,
    body: ChatRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    _enforce_rate_limit(uid, email)
    repo.add_chat_message(workspace_id, uid, "user", body.question)

    q_embedding = embed_text(body.question)
    top_chunks = repo.search_chunks(workspace_id, uid, q_embedding, top_k=5)
    rag_res = generate_rag_answer(body.question, top_chunks)

    saved_msg = repo.add_chat_message(
        workspace_id=workspace_id,
        user_id=uid,
        role="assistant",
        content=rag_res["answer"],
        citations=rag_res["citations"],
        blocked=rag_res["blocked"],
    )
    repo.log_ai_usage(uid, email, "chat", workspace_id=workspace_id, tokens_estimated=300)
    return _ok(
        {
            "message": saved_msg,
            "suggested_questions": rag_res.get("suggested_questions", []),
        }
    )


@app.post("/api/workspaces/{workspace_id}/outputs/generate")
def generate_output(
    workspace_id: str,
    body: OutputGenerateRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    ctx = _build_sources_context(ws)
    if not ctx:
        raise HTTPException(status_code=400, detail="TIL을 생성하려면 먼저 학습 소스를 1개 이상 등록해 주세요.")

    _enforce_rate_limit(uid, email)
    try:
        md = generate_output_markdown(
            workspace_title=ws["title"],
            sources_context=ctx,
            quiz_summary=_build_quiz_summary(ws),
            chat_summary=_build_chat_summary(ws),
            template_type=body.template_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"마크다운 생성 실패: {exc}") from exc

    label = "[면접 Q&A] " if body.template_type == "interview_qa" else "[TIL] "
    saved = repo.save_output(workspace_id, uid, body.template_type, f"{label}{ws['title']}", md)
    repo.log_ai_usage(uid, email, body.template_type, workspace_id=workspace_id, tokens_estimated=len(md) // 3)
    return _ok(saved, "마크다운 초안이 생성되었습니다.")


@app.post("/api/workspaces/{workspace_id}/outputs/stream")
def stream_output(
    workspace_id: str,
    body: OutputGenerateRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> StreamingResponse:
    uid, email = _resolve_user(x_user_id, x_user_email)
    ws = repo.get_workspace(workspace_id, uid)
    if not ws:
        raise HTTPException(status_code=404, detail="워크스페이스를 찾을 수 없습니다.")

    ctx = _build_sources_context(ws)
    if not ctx:
        raise HTTPException(status_code=400, detail="먼저 학습 소스를 1개 이상 등록해 주세요.")

    _enforce_rate_limit(uid, email)

    def event_stream():
        accumulated = []
        try:
            for chunk in stream_output_markdown(
                workspace_title=ws["title"],
                sources_context=ctx,
                quiz_summary=_build_quiz_summary(ws),
                chat_summary=_build_chat_summary(ws),
                template_type=body.template_type,
            ):
                accumulated.append(chunk)
                yield f"data: {json.dumps({'token': chunk}, ensure_ascii=False)}\n\n"

            full_md = "".join(accumulated).strip()
            label = "[면접 Q&A] " if body.template_type == "interview_qa" else "[TIL] "
            saved = repo.save_output(workspace_id, uid, body.template_type, f"{label}{ws['title']}", full_md)
            repo.log_ai_usage(uid, email, body.template_type, workspace_id=workspace_id, tokens_estimated=len(full_md) // 3)
            yield f"data: {json.dumps({'done': True, 'output': saved}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.put("/api/workspaces/{workspace_id}/outputs/{output_id}")
def update_output(
    workspace_id: str,
    output_id: str,
    body: OutputUpdateRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    uid, _ = _resolve_user(x_user_id, x_user_email)
    updated = repo.update_output(output_id, workspace_id, uid, body.markdown_content)
    if not updated:
        raise HTTPException(status_code=404, detail="수정할 마크다운 문서를 찾을 수 없습니다.")
    return _ok(updated, "마크다운이 저장되었습니다.")


@app.get("/api/admin/stats")
def admin_stats(
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    _, email = _resolve_user(x_user_id, x_user_email)
    _require_admin(email)
    return _ok(repo.get_admin_stats())


@app.patch("/api/admin/users/limit")
def admin_update_user_limit(
    body: AdminLimitUpdateRequest,
    x_user_id: str | None = Header(default=None),
    x_user_email: str | None = Header(default=None),
) -> dict[str, Any]:
    _, email = _resolve_user(x_user_id, x_user_email)
    _require_admin(email)
    updated = repo.set_user_daily_limit(body.user_email, body.daily_ai_limit)
    return _ok(updated, "사용자 일일 AI 호출 한도가 업데이트되었습니다.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=PORT)
