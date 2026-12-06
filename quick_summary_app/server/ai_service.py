import json
from typing import Any

import fitz
from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_TEXT_MODEL


def extract_file_text(raw: bytes, filename: str, password: str = "") -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"유효하지 않은 PDF 파일입니다: {exc}") from exc
        try:
            if doc.needs_pass:
                ok = any(doc.authenticate(pw) for pw in (password or "", ""))
                if not ok:
                    raise ValueError("비밀번호로 잠긴 PDF입니다. 비밀번호를 입력하거나 해제 후 올려 주세요.")
            parts = []
            for idx in range(min(len(doc), 30)):
                txt = (doc[idx].get_text("text") or "").strip()
                if txt:
                    parts.append(txt)
            full_text = "\n\n".join(parts).strip()
            if len(full_text) >= 20:
                return full_text
        finally:
            doc.close()

        if GEMINI_API_KEY:
            client = genai.Client(api_key=GEMINI_API_KEY)
            resp = client.models.generate_content(
                model=GEMINI_TEXT_MODEL,
                contents=[
                    types.Part.from_bytes(data=raw, mime_type="application/pdf"),
                    "이 PDF의 핵심 텍스트 내용을 한국어로 깔끔하게 추출하라.",
                ],
                config=types.GenerateContentConfig(temperature=0.1),
            )
            ocr = (resp.text or "").strip()
            if ocr:
                return ocr
        raise ValueError("PDF에서 추출할 텍스트가 없습니다.")

    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        text = raw.decode("cp949", errors="ignore").strip()
    if not text:
        raise ValueError("파일 내용이 비어 있습니다.")
    return text


def summarize_and_extract(text: str, custom_title: str = "") -> dict[str, Any]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        "아래 텍스트/메모를 분석해서 반드시 JSON 객체로만 반환하라.\n"
        "JSON 스키마:\n"
        '{"title": "짧고 명확한 한국어 제목 (25자 이내)", '
        '"summary_bullets": ["핵심 요약 1", "핵심 요약 2", "핵심 요약 3"], '
        '"todos": [{"task": "실행 가능한 할 일", "done": false}], '
        '"tags": ["태그1", "태그2", "태그3"]}\n\n'
        f"사용자 지정 제목(있으면 우선 반영): {custom_title or '없음'}\n\n"
        f"[원본 내용]\n{text[:20000]}"
    )

    resp = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.25,
        ),
    )
    parsed = json.loads((resp.text or "{}").strip())
    return {
        "title": (custom_title.strip() or str(parsed.get("title") or "AI 요약 노트"))[:80],
        "summary_bullets": [str(x) for x in (parsed.get("summary_bullets") or [])][:5],
        "todos": [
            {"task": str(t.get("task") if isinstance(t, dict) else t), "done": False}
            for t in (parsed.get("todos") or [])
        ][:8],
        "tags": [str(tag).lstrip("#")[:20] for tag in (parsed.get("tags") or [])][:5],
    }
