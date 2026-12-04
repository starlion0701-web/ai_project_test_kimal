# LearnFlow AI

강의 PDF, 코드 스니펫, 기술 아티클 URL을 업로드하면 AI 자동 퀴즈와 출처 기반 RAG Q&A(도메인 가드레일 포함)를 거쳐 즉시 발행 가능한 기술 블로그/TIL 마크다운 초안으로 원클릭 변환해 주는 능동적 학습 파이프라인 웹 서비스입니다.

## 아키텍처 구성
- **UI/UX Design (Google Stitch)**: `LearnFlow AI` 프로젝트 (`projects/5018719823434859391`)
- **Frontend / Web App (`/gas`)**: Google Apps Script (`code.gs`, `index.html`, `appsscript.json`) + Tailwind CSS
- **Backend / AI API (`/server`)**: Python FastAPI + Google Gemini AI (`gemini-2.5-flash`, `text-embedding-004`) + Docker (Google Cloud Run 배포)
- **Database / Vector DB (Supabase)**: PostgreSQL + `pgvector` (768차원 코사인 유사도 검색, 전 테이블 RLS 활성화)
