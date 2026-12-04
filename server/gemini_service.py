import hashlib
import json
import math
import re
from typing import Any, Iterator

from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GEMINI_EMBED_MODEL,
    GEMINI_TEXT_MODEL,
    OUT_OF_SCOPE_REFUSAL,
    RAG_SIMILARITY_THRESHOLD,
)

_OUT_OF_SCOPE_PATTERNS = [
    r"점심\s*메뉴",
    r"저녁\s*메뉴",
    r"오늘\s*날씨",
    r"내일\s*날씨",
    r"최신\s*영화",
    r"영화\s*순위",
    r"로또\s*번호",
    r"연예인",
    r"아이돌",
    r"맛집\s*추천",
    r"주식\s*추천",
    r"운세",
]


def _get_client() -> genai.Client | None:
    if not GEMINI_API_KEY:
        return None
    return genai.Client(api_key=GEMINI_API_KEY)


def _fallback_embedding(text: str, dims: int = 768) -> list[float]:
    vec = [0.0] * dims
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if not cleaned:
        return vec
    tokens = re.findall(r"[a-z0-9가-힣_]+", cleaned)
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = _get_client()
    if not client:
        return [_fallback_embedding(t) for t in texts]

    results: list[list[float]] = []
    batch_size = 20
    models_to_try = [GEMINI_EMBED_MODEL]
    for fallback_model in ("gemini-embedding-001", "text-embedding-004"):
        if fallback_model not in models_to_try:
            models_to_try.append(fallback_model)

    active_model: str | None = None
    for i in range(0, len(texts), batch_size):
        batch = [t[:6000] for t in texts[i : i + batch_size]]
        embedded_batch: list[list[float]] | None = None

        candidates = [active_model] if active_model else models_to_try
        for model_name in candidates:
            try:
                config = types.EmbedContentConfig(output_dimensionality=768)
                resp = client.models.embed_content(
                    model=model_name,
                    contents=batch,
                    config=config,
                )
                if resp.embeddings and len(resp.embeddings) == len(batch):
                    embedded_batch = [list(e.values) for e in resp.embeddings]
                    active_model = model_name
                    break
            except Exception:
                continue

        if embedded_batch is not None:
            results.extend(embedded_batch)
        else:
            results.extend(_fallback_embedding(t) for t in batch)

    return results


def extract_text_from_pdf_with_gemini(data: bytes, filename: str) -> str:
    client = _get_client()
    if not client:
        return ""
    try:
        pdf_part = types.Part.from_bytes(data=data, mime_type="application/pdf")
        resp = client.models.generate_content(
            model=GEMINI_TEXT_MODEL,
            contents=[
                pdf_part,
                (
                    "이 PDF 문서의 모든 텍스트, 핵심 도표 설명, 코드 블록을 페이지 순서대로 빠짐없이 추출해 정리하라. "
                    "가능하면 `[Page N]` 형식으로 페이지를 구분하여 순수 텍스트/마크다운으로 반환하라."
                ),
            ],
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return (resp.text or "").strip()
    except Exception:
        return ""


def _is_obviously_out_of_scope(question: str) -> bool:
    q = question.strip()
    for pat in _OUT_OF_SCOPE_PATTERNS:
        if re.search(pat, q, flags=re.IGNORECASE):
            return True
    return False


def _has_lexical_overlap(question: str, chunks: list[dict[str, Any]]) -> bool:
    q_tokens = {
        t for t in re.findall(r"[a-z0-9가-힣_]{2,}", question.lower())
        if t not in {"이것", "무엇", "어디", "어떻게", "알려줘", "설명해", "관련", "대한", "에서"}
    }
    if not q_tokens:
        return False
    combined = " ".join(c.get("content", "").lower() for c in chunks)
    return any(tok in combined for tok in q_tokens)


def generate_rag_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    if _is_obviously_out_of_scope(question):
        return {
            "answer": OUT_OF_SCOPE_REFUSAL,
            "citations": [],
            "blocked": True,
            "suggested_questions": [],
        }

    if not retrieved_chunks:
        return {
            "answer": OUT_OF_SCOPE_REFUSAL,
            "citations": [],
            "blocked": True,
            "suggested_questions": [],
        }

    max_sim = max(float(c.get("similarity", 0.0)) for c in retrieved_chunks)
    if max_sim < RAG_SIMILARITY_THRESHOLD and not _has_lexical_overlap(question, retrieved_chunks):
        return {
            "answer": OUT_OF_SCOPE_REFUSAL,
            "citations": [],
            "blocked": True,
            "suggested_questions": [],
        }

    context_blocks = []
    citations = []
    for idx, ch in enumerate(retrieved_chunks, start=1):
        meta = ch.get("metadata", {})
        cite_label = meta.get("citation") or meta.get("source_title") or f"소스 #{idx}"
        context_blocks.append(f"[출처 {idx}: {cite_label}]\n{ch['content']}")
        citations.append(
            {
                "label": cite_label,
                "source_type": meta.get("source_type", "text"),
                "similarity": ch.get("similarity", 0.0),
                "excerpt": ch["content"][:180],
            }
        )

    client = _get_client()
    if not client:
        return {
            "answer": (
                "GEMINI_API_KEY가 설정되지 않아 검색된 컨텍스트 요약만 표시합니다.\n\n"
                + "\n\n".join(context_blocks[:2])
            ),
            "citations": citations[:3],
            "blocked": False,
            "suggested_questions": [
                "업로드된 PDF 이론과 코드 구현의 연결 고리를 설명해 줘",
                "핵심 개념 3줄 요약해 줘",
                "실무 적용 시 주의할 예외 처리 포인트는?",
            ],
        }

    system_instruction = (
        "너는 LearnFlow AI의 학습 튜터 챗봇이다.\n"
        "반드시 아래 규칙을 엄격히 지켜라:\n"
        "1. 제공된 [학습 자료 컨텍스트]에 근거하여 이론(PDF/아티클)과 코드 구현을 연결해 한국어로 명확히 설명하라.\n"
        "2. 답변에 참고한 출처([출처 N])를 자연스럽게 명시하라.\n"
        "3. 만약 사용자의 질문이 업로드된 학습 자료, 기술 학습, 포트폴리오 주제와 무관한 일반 잡담·날씨·음식·영화·연예·일상 질문이라면 "
        "다른 설명을 절대 덧붙이지 말고 정확히 아래 문장만 그대로 출력하라:\n"
        f"{OUT_OF_SCOPE_REFUSAL}"
    )

    user_prompt = (
        f"[학습 자료 컨텍스트]\n" + "\n\n---\n\n".join(context_blocks) + f"\n\n[사용자 질문]\n{question}"
    )

    resp = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    answer_text = (resp.text or "").strip()

    if OUT_OF_SCOPE_REFUSAL in answer_text:
        return {
            "answer": OUT_OF_SCOPE_REFUSAL,
            "citations": [],
            "blocked": True,
            "suggested_questions": [],
        }

    return {
        "answer": answer_text or OUT_OF_SCOPE_REFUSAL,
        "citations": citations[:4],
        "blocked": False,
        "suggested_questions": [
            "이 코드에서 PDF 이론이 적용된 핵심 함수를 짚어줘",
            "이 개념에서 자주 틀리는 함정이나 예외 케이스는?",
            "면접에서 이 주제로 나올 수 있는 꼬리 질문을 알려줘",
        ],
    }


def generate_quiz_questions(sources_context: str, num_questions: int = 5) -> list[dict[str, Any]]:
    client = _get_client()
    if not client:
        raise RuntimeError("GEMINI_API_KEY가 설정되지 않아 퀴즈를 생성할 수 없습니다.")

    prompt = (
        f"아래 학습 자료를 바탕으로 핵심 개념 이해도와 코드 독해력을 점검하는 한국어 퀴즈 {num_questions}문항을 JSON 배열로 생성하라.\n"
        "반드시 아래 3가지 유형을 혼합 출제하라:\n"
        '- "multiple_choice" (4지선다, options 배열 4개 필수)\n'
        '- "short_answer" (핵심 키워드 단답형, options는 빈 배열)\n'
        '- "fill_blank" (코드 또는 개념의 빈칸 `___` 채우기, options는 빈 배열)\n\n'
        "각 문항 객체는 정확히 다음 필드를 포함해야 한다:\n"
        '{"id": 1, "type": "multiple_choice"|"short_answer"|"fill_blank", "question": "질문", '
        '"code_snippet": "관련 코드가 있으면 문자열, 없으면 빈 문자열", '
        '"options": ["보기1", "보기2", "보기3", "보기4"], '
        '"answer": "정답 문자열", "explanation": "정답 및 오답 해설", "citation": "근거 출처 (예: 파일명 p.3 또는 코드 L10-25)"}\n\n'
        f"[학습 자료]\n{sources_context[:24000]}"
    )

    resp = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    raw = (resp.text or "[]").strip()
    data = json.loads(raw)
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if not isinstance(data, list):
        raise ValueError("퀴즈 JSON 형식이 올바르지 않습니다.")
    return data[:num_questions]


def _build_output_prompt(
    workspace_title: str,
    sources_context: str,
    quiz_summary: str,
    chat_summary: str,
    template_type: str,
) -> tuple[str, str]:
    if template_type == "interview_qa":
        sys_inst = (
            "너는 시니어 기술 면접관이자 개발자 멘토다. "
            "제공된 학습 자료와 학습 이력을 기반으로 즉시 면접 대비에 활용할 수 있는 고품질 마크다운 시트를 한국어로 작성하라."
        )
        prompt = (
            f"주제: {workspace_title}\n\n"
            "아래 구조의 [기술 면접 예상 Q&A 시트] 마크다운을 작성하라:\n"
            "# [면접 대비] 제목 및 핵심 태그\n"
            "## 1. 핵심 개념 한 줄 정리\n"
            "## 2. 예상 기술 면접 질문 & 모범 답변 (5문항 이상, 각 문항별 핵심 코드 포인트 포함)\n"
            "## 3. 심화 꼬리 질문 대응 전략\n"
            "## 4. 면접 전 최종 체크리스트 (`- [ ]` 형식)\n\n"
            f"[업로드된 학습 자료]\n{sources_context[:24000]}\n\n"
            f"[퀴즈 복습 이력]\n{quiz_summary[:3000]}\n\n"
            f"[Q&A 학습 이력]\n{chat_summary[:3000]}"
        )
        return sys_inst, prompt

    sys_inst = (
        "너는 기술 블로그 전문 테크니컬 라이터다. "
        "업로드된 PDF 이론과 코드 스니펫, 퀴즈/Q&A 학습 이력을 유기적으로 결합해 즉시 GitHub TIL이나 기술 블로그에 발행 가능한 "
        "완성도 높은 마크다운 초안을 한국어로 작성하라."
    )
    prompt = (
        f"주제: {workspace_title}\n\n"
        "반드시 아래 6단계 고정 스키마를 정확히 순서대로 지켜 TIL 마크다운 초안을 작성하라:\n"
        "# [TIL] 제목\n"
        "> **Tags:** `#태그1` `#태그2` `#태그3`\n\n"
        "## 1. 한 줄 요약 (TL;DR)\n"
        "## 2. 핵심 개념 정리 (이론)\n"
        "## 3. 코드 분석 및 구현 포인트\n"
        "(실제 업로드된 코드 블록을 문법 강조와 함께 인용하고 핵심 로직 설명)\n"
        "## 4. 회고 및 배운 점 (Key Takeaways)\n"
        "## 5. 복습 체크리스트\n"
        "(`- [ ]` 마크다운 체크박스 4~6개)\n\n"
        f"[업로드된 학습 자료]\n{sources_context[:24000]}\n\n"
        f"[퀴즈 복습 이력]\n{quiz_summary[:3000]}\n\n"
        f"[Q&A 학습 이력]\n{chat_summary[:3000]}"
    )
    return sys_inst, prompt


def generate_output_markdown(
    workspace_title: str,
    sources_context: str,
    quiz_summary: str,
    chat_summary: str,
    template_type: str = "til",
) -> str:
    client = _get_client()
    if not client:
        raise RuntimeError("GEMINI_API_KEY가 설정되지 않아 TIL 마크다운을 생성할 수 없습니다.")

    sys_inst, prompt = _build_output_prompt(
        workspace_title, sources_context, quiz_summary, chat_summary, template_type
    )
    resp = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=0.35,
        ),
    )
    return (resp.text or "").strip()


def stream_output_markdown(
    workspace_title: str,
    sources_context: str,
    quiz_summary: str,
    chat_summary: str,
    template_type: str = "til",
) -> Iterator[str]:
    client = _get_client()
    if not client:
        raise RuntimeError("GEMINI_API_KEY가 설정되지 않아 스트리밍 생성을 수행할 수 없습니다.")

    sys_inst, prompt = _build_output_prompt(
        workspace_title, sources_context, quiz_summary, chat_summary, template_type
    )
    stream = client.models.generate_content_stream(
        model=GEMINI_TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=0.35,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


def generate_suggested_questions(sources_context: str) -> list[str]:
    default_chips = [
        "이 코드에서 이론(PDF/문서)이 직접 적용된 부분은 어디인가요?",
        "핵심 개념을 3줄로 요약해 주세요.",
        "실제 프로젝트에 적용할 때 주의할 예외 처리는 무엇인가요?",
    ]
    client = _get_client()
    if not client or not sources_context.strip():
        return default_chips
    try:
        resp = client.models.generate_content(
            model=GEMINI_TEXT_MODEL,
            contents=(
                "아래 학습 자료에 대해 학습자가 물어보면 좋을 한국어 추천 질문 3개만 JSON 문자열 배열로 반환하라.\n\n"
                f"{sources_context[:8000]}"
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        items = json.loads((resp.text or "[]").strip())
        if isinstance(items, list) and len(items) >= 3:
            return [str(x) for x in items[:3]]
    except Exception:
        pass
    return default_chips
