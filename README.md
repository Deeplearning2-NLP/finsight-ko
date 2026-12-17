# FinSight-ko

한국어 DART 사업보고서를 회사·사업연도별로 검색하고, 재무 수치는 OpenDART 공식 값과 Python 계산으로 답하는 질의응답 시스템이다. 공시 문서로 직접 파인튜닝한 KURE 임베딩과 리랭커를, 같은 데이터·같은 지표에서 공개 모델과 비교한다.
성균관대 DSC3033 딥러닝2: 자연어처리 기말 프로젝트 (6팀: 백윤우 · 임병건 · 박채영).

> 이 프로젝트의 출력은 투자 권유가 아니다.

- 결과 숫자 모음: [`docs/final/results.md`](docs/final/results.md)
- 보고서 보완 분석 (사후): [`docs/final/report_addenda.md`](docs/final/report_addenda.md)
- 숫자별 재현 명령: [`docs/final/reproduce.md`](docs/final/reproduce.md)
- 사람 작성 test 프로토콜과 잠금: [`docs/human_test_protocol.md`](docs/human_test_protocol.md), [`docs/human_test_lock.sha256`](docs/human_test_lock.sha256)

## 1. 설치
Python 3.10, NVIDIA GPU 1장(24 GB, RTX 4090에서 확인). 환경은 두 개다.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
pytest -q
```

LLM 생성(EXAONE 답변, Qwen 학습 쌍 생성, EEVE 평가셋 초안)은 vLLM 전용 가상환경에서 돌린다.

```bash
python -m venv vllm-venv && vllm-venv/bin/pip install -r requirements-vllm.txt
```

서버마다 다른 경로는 git에 올리지 않는 `scripts/local_env.sh`에 적는다. 실행 스크립트(`scripts/*_run.sh`)가 이 파일을 읽는다.

```bash
cp scripts/local_env.example.sh scripts/local_env.sh   # HF_HOME, VLLM_PY(vLLM 환경의 python 경로)를 채운다
cp .env.example .env                                  # OPENDART_API_KEY를 채운다 (커밋 금지)
```

## 2. 데이터 준비
`data/`와 `outputs/`는 git에 없다. 라이선스(FinDartBench CC BY-NC 4.0 재배포 금지)와 용량 때문이다. 아래 순서로 다시 만든다. OpenDART 호출은 모두 `data/raw/opendart/`에 캐시되며, 일일 한도 안에서 돈다. 자세한 출처와 호출 수는 [`docs/data.md`](docs/data.md)에 있다.

| 단계 | 명령 | 만들어지는 것 |
|---|---|---|
| 공개 데이터 받기 | `python scripts/download_data.py --only dartdoc findartbench autorag` | `data/raw/` (Dartdoc, FinDartBench, AutoRAGRetrieval) |
| 평가 코퍼스 (10개사 × 2022–2024, 30건) | `python scripts/build_corpus.py` | `data/processed/corpus_a.jsonl` (34,427청크), `filings_a.csv` |
| 학습 코퍼스 (평가와 겹치지 않는 20개사, 60건) | `python scripts/build_corpus.py --set train` | `data/processed/corpus_train.jsonl`, `filings_train.csv` |
| 재무 수치 정답 | `python scripts/build_financials.py`, `python scripts/opendart_fetch_main.py` | `data/processed/financials_a.csv`, OpenDART 계정·주요정보 캐시 |
| 학습 쌍 (Qwen2.5-7B-Instruct, vLLM) | `python scripts/m1_chunks.py` → `$VLLM_PY scripts/pairs_pilot_generate.py --in m1_source_chunks.jsonl --prefix m1` → `python scripts/m1_build.py` | `data/train/pairs_m1.jsonl` (4,646쌍) |
| 자체 평가셋 | `bash scripts/evalset_draft_run.sh`, `python scripts/evalset_v1.py`, `python scripts/evalset_v1_1.py` | `data/eval/evalset_v1.jsonl`, `evalset_v1_1.jsonl` |
| 사람 작성 test 100문항 | 레포에 포함 | [`splits/human_test_v1.jsonl`](splits/human_test_v1.jsonl) → `data/eval/`로 복사 |

분할과 ID는 [`splits/`](splits/)에 있다(FinDartBench는 ID만). 학습·평가 겹침이 0인지는 `python scripts/check_splits.py`로 확인한다.

## 3. 보고서 표·그림 → 재현 명령
행 번호는 [`docs/final/reproduce.md`](docs/final/reproduce.md)의 행이다. 입력·출력 파일, 커밋, seed는 그 행에 있다. bootstrap은 모두 1,000회, seed 42다.

| 보고서의 표·그림 | 평가셋 (n) | 명령 | reproduce.md |
|---|---|---|---|
| 학습: 파인튜닝 KURE, KLUE-RoBERTa 리랭커, bge 리랭커 (파인튜닝) | 학습 쌍 4,646 | `python scripts/train_embedding_m.py --neg hard`, `python scripts/train_reranker_m.py --base klue/roberta-base --tag klue`, `... --base BAAI/bge-reranker-v2-m3 --tag bge` (설정: [`configs/`](configs/)) | 학습 표 |
| 표 A 임베딩 비교, 그림 `fig_main_gain` | FinDartBench test 1,947 / 자체 test 134 / 사람 test 90 | `bash scripts/midterm_run.sh`, `bash scripts/evalset_v1_run.sh`, `bash scripts/human_test_run.sh` | 3-1 ~ 3-3, 13-1 |
| 하위 집단·차이의 차이, 그림 `fig_subgroup` | FinDartBench test 1,947 | `python scripts/analysis_13w.py` | 3-5, 3-6 |
| 표 B 리랭커 비교, 그림 `fig_reranker` | FinDartBench test 1,947 / 자체 test 134 | 위와 같은 실행 | 4-1 ~ 4-4 |
| 리랭커 분해(리랭킹 효과 / 학습 효과), 그림 `fig_reranker_split` | 세 평가셋 | `python scripts/addenda_h1_h2.py` | A-H2 |
| 표 C 수치 검증, 그림 `fig_numeric` | 자체 test 수치 96 | `$VLLM_PY scripts/numeric_qa.py generate --split test` → `python scripts/numeric_qa.py grade --split test` | 5-1 ~ 5-3 |
| 학습 쌍 필터 재학습, 그림 `fig_g3_filter` | FinDartBench dev 672, 자체 dev 43 | `bash scripts/g13_run.sh` | 6-1 ~ 6-3 |
| 오류 분석, 그림 `fig_other_company` | 세 평가셋 | `python scripts/analysis_13w.py`, `python scripts/three_set_pairs.py` | 7-1 ~ 7-6 |
| 표 D 세 평가셋 요약, 표 E 사람 test 수치 | 사람 test 90 / 수치 70 | `bash scripts/human_test_run.sh` (잠금 검사 포함), `python scripts/human_test_numeric_key.py grade` | 13-1 ~ 13-10 |
| 보완 분석 H1–H6 (사후) | 사람 test 외 | `python scripts/addenda_*.py` → `python scripts/addenda_build.py` | A-H1 ~ A-그림 |
| 그림 전부 | — | `python scripts/final_figures.py` | A-그림 |

사람 작성 test는 프로토콜을 잠근 뒤 한 번만 실행했다. 잠금 당시 파일의 해시는 커밋 `d260882`에서 `python scripts/human_test_lock.py verify`로 확인한다(이후 서버 경로 비공개 처리로 스크립트 5개의 주석·경로 줄이 바뀌었다. `docs/decisions.md` 2026-12-08).

## 4. 디렉터리 구조
```
src/finsight/      라이브러리: tokenize, bm25, metrics, numbers(숫자·단위 정규화), metadata, query_meta(회사·연도 추출), grading, opendart
scripts/           데이터 수집, 학습, 평가, 채점, 그림 (최종 결과에 쓰는 것)
scripts/archive/   최종 결과에 쓰지 않은 탐색 실험·중간 발표 자료 생성 스크립트 (보관용, 경로가 한 단계 깊어 그대로는 실행되지 않음)
configs/           학습 설정 (파인튜닝 KURE, KLUE-RoBERTa 리랭커, bge 리랭커)
splits/            분할·ID 파일, 사람 작성 test 문항
tests/             pytest
docs/final/        결과(results.md), 보완 분석(report_addenda.md), 재현 표(reproduce.md), 그림(fig_*.png, .pdf)
docs/              결정 로그(decisions.md), 데이터 출처(data.md), 교수님 피드백 대응표(feedback-response.md), 프로토콜, 팀 검수 시트(deliverables/)
data/, outputs/    git 제외 (원문, 코퍼스, 체크포인트, 순위, 결과 JSON)
```

## 5. 라이선스·데이터 이용 조건
- 코드: MIT ([`LICENSE`](LICENSE)).
- Dartdoc: CC-BY-4.0. FinDartBench: CC BY-NC 4.0, 수업용 비상업 사용, 재배포 금지(본문은 레포에 없음). OpenDART: 공개 API, 인증키는 `.env`에만 둔다.
- 학습 쌍과 자체 평가셋 초안은 LLM이 생성했고, 일부를 사람이 검수했다(비율은 `docs/data.md`). 사람 작성 test 100문항은 팀이 직접 썼다.
- **이 시스템의 답과 수치는 투자 권유가 아니다.** 공시 원문과 OpenDART 값을 함께 확인해야 한다.
