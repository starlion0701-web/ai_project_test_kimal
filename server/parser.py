import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse

import fitz
import httpx
from bs4 import BeautifulSoup

from config import MAX_PDF_PAGES, MAX_PDF_SIZE_BYTES


class ParsingError(ValueError):
    """Raised when uploaded source content violates constraints or fails to parse."""


def parse_pdf_bytes(
    data: bytes, filename: str, password: str = ""
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    if not data:
        raise ParsingError("PDF 파일 내용이 비어 있습니다.")
    if len(data) > MAX_PDF_SIZE_BYTES:
        raise ParsingError("PDF 파일 크기는 최대 20MB 이하만 허용됩니다.")

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ParsingError(f"손상되었거나 유효하지 않은 PDF 파일입니다: {exc}") from exc

    try:
        if doc.needs_pass:
            ok = False
            for candidate in (password or "", ""):
                if doc.authenticate(candidate):
                    ok = True
                    break
            if not ok:
                raise ParsingError(
                    "비밀번호로 잠긴 PDF입니다. 아래 비밀번호 입력란에 암호를 입력하거나 암호를 해제한 뒤 다시 업로드해 주세요."
                )

        total_pages = len(doc)
        if total_pages == 0:
            raise ParsingError("PDF에서 페이지를 찾을 수 없습니다.")

        truncated = total_pages > MAX_PDF_PAGES
        limit_pages = min(total_pages, MAX_PDF_PAGES)

        segments: list[dict[str, Any]] = []
        full_parts: list[str] = []

        for idx in range(limit_pages):
            page_num = idx + 1
            text = (doc[idx].get_text("text") or "").strip()
            if not text:
                continue
            full_parts.append(f"[Page {page_num}]\n{text}")
            segments.append(
                {
                    "text": text,
                    "metadata": {
                        "source_type": "pdf",
                        "source_title": filename,
                        "page": page_num,
                        "citation": f"{filename} p.{page_num}",
                    },
                }
            )

        full_text = "\n\n".join(full_parts).strip()
        meta = {
            "page_count": total_pages,
            "processed_pages": limit_pages,
            "truncated": truncated,
            "size_bytes": len(data),
            "needs_ocr": len(full_text) < 20,
            "parser": "pymupdf",
        }
        return full_text, segments, meta
    except ParsingError:
        raise
    except Exception as exc:
        raise ParsingError(f"PDF 텍스트 추출 중 오류가 발생했습니다: {exc}") from exc
    finally:
        doc.close()


def parse_code_snippet(
    code: str, filename: str, language: str = "text"
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    cleaned = code.strip()
    if not cleaned:
        raise ParsingError("코드 또는 텍스트 내용이 비어 있습니다.")
    if len(cleaned.encode("utf-8")) > MAX_PDF_SIZE_BYTES:
        raise ParsingError("입력 크기가 최대 허용 용량(20MB)을 초과했습니다.")

    lines = cleaned.splitlines()
    lines_per_segment = 45
    segments: list[dict[str, Any]] = []

    for start_idx in range(0, len(lines), lines_per_segment):
        end_idx = min(start_idx + lines_per_segment, len(lines))
        block = "\n".join(lines[start_idx:end_idx])
        line_start = start_idx + 1
        line_end = end_idx
        segments.append(
            {
                "text": f"```{language}\n{block}\n```",
                "metadata": {
                    "source_type": "code",
                    "source_title": filename,
                    "language": language,
                    "line_start": line_start,
                    "line_end": line_end,
                    "citation": f"{filename}:L{line_start}-{line_end}",
                },
            }
        )

    meta = {"language": language, "line_count": len(lines)}
    return cleaned, segments, meta


def _validate_public_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ParsingError("유효한 http 또는 https URL을 입력해 주세요.")

    hostname = parsed.hostname
    if not hostname:
        raise ParsingError("유효한 호스트명이 아닙니다.")

    try:
        ip_str = socket.gethostbyname(hostname)
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
        ):
            raise ParsingError("내부 네트워크 또는 로컬 주소는 스크래핑할 수 없습니다.")
    except ParsingError:
        raise
    except Exception:
        pass

    return url.strip()


def scrape_article_url(url: str) -> tuple[str, str, list[dict[str, Any]], dict[str, Any]]:
    safe_url = _validate_public_http_url(url)
    try:
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            resp = client.get(
                safe_url,
                headers={"User-Agent": "LearnFlowAI-Bot/1.1 (+https://learnflow.ai)"},
            )
            resp.raise_for_status()
    except Exception as exc:
        raise ParsingError(f"URL 콘텐츠를 가져오지 못했습니다: {exc}") from exc

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = (soup.title.string.strip() if soup.title and soup.title.string else safe_url)[:120]
    main = soup.find("article") or soup.find("main") or soup.body or soup

    extracted_blocks: list[str] = []
    for elem in main.find_all(["h1", "h2", "h3", "p", "pre", "li"]):
        txt = elem.get_text(" ", strip=True)
        if not txt or len(txt) < 2:
            continue
        if elem.name == "pre":
            extracted_blocks.append(f"```\n{elem.get_text().strip()}\n```")
        elif elem.name in ("h1", "h2", "h3"):
            extracted_blocks.append(f"## {txt}")
        else:
            extracted_blocks.append(txt)

    full_text = "\n\n".join(extracted_blocks).strip()
    if not full_text:
        full_text = main.get_text("\n", strip=True)
    if not full_text:
        raise ParsingError("웹 페이지에서 추출할 본문 텍스트를 찾지 못했습니다.")

    if len(full_text) > 80_000:
        full_text = full_text[:80_000]

    segments = [
        {
            "text": full_text,
            "metadata": {
                "source_type": "url",
                "source_title": title,
                "origin_url": safe_url,
                "citation": f"URL: {title}",
            },
        }
    ]
    meta = {"origin_url": safe_url, "char_count": len(full_text)}
    return title, full_text, segments, meta


def chunk_segments(
    segments: list[dict[str, Any]], chunk_size: int = 1000, overlap: int = 150
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for seg in segments:
        text = seg["text"].strip()
        base_meta = dict(seg.get("metadata", {}))
        if len(text) <= chunk_size:
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "content": text,
                    "metadata": base_meta,
                }
            )
            chunk_index += 1
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            slice_text = text[start:end].strip()
            if slice_text:
                chunks.append(
                    {
                        "chunk_index": chunk_index,
                        "content": slice_text,
                        "metadata": base_meta,
                    }
                )
                chunk_index += 1
            if end >= len(text):
                break
            start = max(0, end - overlap)

    return chunks
