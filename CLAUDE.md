# CLAUDE.md — FinSight-ko

Claude Code가 이 레포에서 작업할 때 먼저 읽는 프로젝트 맥락. 결정이 바뀌면 이 파일과 `docs/decisions.md`를 같이 고친다.

## 프로젝트 한 줄
DART 사업보고서(한국어)를 기업·사업연도별로 검색·비교하고, 재무 수치는 OpenDART 공식 값으로 검증하는 질의응답 시스템.
성균관대 DSC3033 딥러닝2: 자연어처리 기말 프로젝트 (6팀: 백윤우, 임병건, 박채영).

## 교수님 요구사항 (최우선, 2026-10-18 피드백)
- **직접 학습(미세조정)한 모델이 반드시 있어야 한다.** 기성 검색기·LLM API·LangChain 조립만으로는 부족 ("시스템 조립" 판정).
- **기준선 vs 직접 학습 모델**을 같은 데이터·같은 지표로 비교하는 것이 프로젝트의 중심.
- 한국어 전처리(형태소 분석, 숫자·단위 정규화)의 효과를 숫자로 보여줄 것.
- 틀린 예 약 30개를 직접 읽고 유형별로 정리하는 **오류 분석**은 필수.
- RAG·에이전트·데모는 확장 목표(15주차 내용). 12주차 중간 발표(11/16 주간)까지 기준선 + 첫 미세조정 결과가 나와야 함.

> 진행 상황과 남은 할 일은 `docs/feedback-response.md` 대응표를 기준으로 한다. 처음이면 `docs/handoff.md`, 이번 주 작업은 `docs/proposal-tasks.md`(T0–T7, 완료) → `docs/proposal-tasks-2.md`(P1–P5, 완료) → `docs/proposal-tasks-3.md`(Q1–Q7, 완료) → `docs/proposal-tasks-4.md`(R1–R3, 완료) → `docs/proposal-tasks-5.md`(S1–S2) → 중간: `docs/midterm-plan.md`(M1–M8) → `docs/midterm-tasks-final.md`(F1–F6, 완료) → `docs/next-tasks-13w.md`(G1–G6) → **최종: `docs/final/results.md`(숫자 모음), `docs/final/checkin_1204.md`, `docs/human_test_protocol.md`**.

## 대표 실험
1. **검색 임베딩 미세조정 (핵심):** 사업보고서로 만든 "질문–근거 문단" 쌍(LLM 생성 + 검수, 수천 개)으로 한국어 BERT 계열 임베딩(KURE-v1 / KoE5 / KLUE-BERT 기반)을 대조 학습. 같은 회사 다른 사업연도 문단을 hard negative로 사용.
   비교: 공백 BM25 → 형태소 BM25 → 공개 임베딩 → **미세조정 임베딩** → 하이브리드 → (선택) 재정렬.
2. **수치 검증:** LLM 단독 / RAG / RAG + OpenDART 조회·Python 계산. "수치 검증이 틀린 숫자를 얼마나 줄이는가".
3. (선택) cross-encoder 재정렬 학습, 수치 추출 태거(항목–연도–값–단위) vs 정규식.

## 데이터
| 데이터 | 용도 | 주의 |
|---|---|---|
| Dartdoc (HF, CC-BY-4.0, 256,548청크) | 검색 코퍼스 | 섹션 II·IV만, 표/숫자 줄 상당수 제거됨, QA 정답 없음 |
| OpenDART API (`fnlttSinglAcntAll`, `document.xml`, `corpCode.xml`, `list.json`) | 재무 수치 정답, 원문(표 포함) | 키는 `.env`, 일 호출 한도, 결과 캐시 |
| FinDartBench (HF, CC BY-NC 4.0, 14,444 QA, 10개사) | QA 평가, context로 검색 평가 | LLM 생성 답변, 비상업, 재배포 금지 |
| AutoRAGRetrieval (질문 114 / 문서 720) | 검색 보조 벤치마크 | LLM 생성 질문이라 BM25에 유리 → 결론은 자체 평가셋으로 |

### 공시 데이터 함정 (반드시 처리)
- `rcept_no` 앞 8자리 = **접수일**, 사업연도 아님. 사업연도는 보고서명 `(YYYY.MM)`에서 추출 → `fiscal_year`.
- 정정공시(`[기재정정]` 등): 같은 사업연도는 최신본만. `is_amended` 필드.
- 연결(CFS) vs 별도(OFS) 구분. OpenDART 상태코드 `013` = "조회된 데이터 없음" (연결재무제표가 없다고 단정 금지). OFS로 대체하면 답변에 표시.
- 단위(원·천원·백만원·억원), 음수 표기(`△`, 괄호), "1조 2,345억 원" → `src/finsight/numbers.py`로 통일.
- **범위 (2026-10-20 확정, 안 A):** 평가 = FinDartBench 10개사(삼성전자, SK하이닉스, LG전자, 현대자동차, 기아, SK텔레콤, 한국전력공사, 국민은행, HMM, 두나무) × 사업연도 2022–2024 사업보고서 30건. 평가 코퍼스는 OpenDART `document.xml` 원문을 직접 파싱(표 포함). 미세조정 학습 쌍은 **평가 대상이 아닌 회사(Q6에서 고른 20개사)의 OpenDART 원문**에서 생성 → 학습 회사와 평가 회사 분리 (2026-10-21 변경: Dartdoc은 표 숫자가 빠져 학습 쌍 품질 43%). Dartdoc은 회사 선정·통계 용도.

## 평가 규칙
- 평가셋 약 200문항: 질문 유형 5개(단일 수치 / 연도 비교 / 기업 비교 / 서술 요약 / 답 없는 질문) × 약 40.
- **dev 50 / test 150.** 튜닝(프롬프트·청크 크기·가중치)은 dev로만. test는 마지막에 한 번.
- 약 30%는 사람이 직접 작성(특히 비교형). LLM 문항과 사람 문항 점수를 따로 보고.
- 답 없는 질문 약 10%. 질문마다 정답 근거 청크 ID 표시.
- 평가셋 생성 LLM ≠ 시스템 LLM. LLM 생성 데이터는 표시하고 검수 비율 기록.
- 미세조정용 학습 쌍과 평가셋은 겹치지 않게(문서/기업-연도 단위로 분리).
- 지표: 검색 Recall@k·MRR@10·nDCG@10 / 수치 Numeric Claim Accuracy·Coverage·Unsupported Claim Rate / 서술형은 사람 평가(LLM judge 쓰면 30문항 사람 채점과 일치도 보고).
- 200문항 95% CI ≈ ±7%p. 작은 차이는 McNemar 검정 또는 한계로 명시.
- seed, 데이터 분할 파일 저장. 재현 가능하게.

## 입력 길이
- Dartdoc 청크 최대 2,000자 → 임베딩 토크나이저 기준 512토큰 이하로 재분할(문단·문장 경계, overlap 50).
- 리랭커 입력(질문+청크) 512토큰은 운영 조건으로 고정. LLM에는 top 3–5 청크만.

## 코드 구조
```
src/finsight/   # 라이브러리 코드 (tokenize, bm25, metrics, numbers, metadata)
scripts/        # 실행 스크립트 (평가, 데이터 수집, 학습)
tests/          # pytest
docs/           # feedback-response.md(교수님 피드백 대응표), decisions.md(결정 로그), data.md(데이터 출처)
data/           # git-ignored. 절대 커밋 금지
```
- 테스트: `pytest -q`. 숫자 정규화·메타데이터 파싱은 테스트 먼저.
- 비밀값은 `.env`(`.env.example` 참고). 키를 코드·로그·노트북 출력에 남기지 말 것.
- LLM API 호출은 응답을 캐시하고, 실행 전 문항 × 실험 × 토큰으로 비용 추정.
- 데모·보고서에 "투자 권유 아님" 문구.

## 파일럿 결과 (2026-10-16, BM25)
- AutoRAGRetrieval R@1: 공백 0.667 → Kiwi 형태소 0.746 → Kiwi 내용어 0.851 (리더보드 1위 임베딩 0.719). R@5 1.0으로 포화 → 보조 지표로만.
- KorQuAD 2.1 장문: 청크 512→128토큰에서 정답 청크 R@1 0.735→0.551 (참고용, Dartdoc에서 재실험 필요).

## 팀 문서
Notion "FinSight — 딥러닝2 기말 프로젝트" (회의록 DB에 날짜별 기록).
- 회의록 항목 형식: **제목은 짧게** (예: "S1–S2 회사 분리 학습"), `결정사항`·`다음 할 일` 속성은 **한 줄(20자 안팎)**, 자세한 내용·숫자는 페이지 본문 맨 위 "## 결정사항 / ## 다음 할 일"에. 정렬은 생성 순(새 항목이 맨 아래).
