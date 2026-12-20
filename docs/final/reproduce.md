# 재현 패키지 (보고서·발표 숫자 → 스크립트·입력·출력·커밋·seed)

`docs/final/results.md` §0, §3–§7, §12, §13의 숫자마다 한 행. 2026-12-08 정리.

## 공통
- **환경:** `P=.venv/bin/python` (검색·학습·채점), `V=<vLLM 가상환경>/bin/python` (EXAONE-3.5-7.8B 생성, vLLM). `HF_HOME=<HF 캐시 경로>`. 경로는 `scripts/local_env.sh`(git 제외, 양식 `scripts/local_env.example.sh`)에 적는다. GPU는 `nvidia-smi`로 빈 것 1장을 골라 `CUDA_VISIBLE_DEVICES`로 준다(RTX 4090 기준).
- **git에 없는 것:** `data/`(원문·코퍼스·평가셋·학습 쌍, 재배포 제한 포함), `outputs/`(체크포인트·순위·결과 JSON), `.env`(OpenDART 키). 다시 만드는 순서는 `docs/handoff.md`와 아래 행의 명령. 체크포인트·임베딩·HF 모델의 sha256은 `docs/human_test_lock.sha256`.
- **분할·ID:** `splits/` (아래 "분할 파일"). 학습·평가 겹침 0 확인: `$P scripts/check_splits.py`
- **학습 설정:** `configs/kure_m_hard.yaml`, `configs/reranker_klue.yaml`, `configs/reranker_bge.yaml`
- **seed:** 학습·분할·부트스트랩 모두 42가 기본(반복 실험은 43, 44). 부트스트랩 1,000회. LLM 생성은 greedy(temperature 0, vLLM seed 42).
- **표시:** **사후** = 결과를 본 뒤 정한 분석(결론 규칙 밖), **탐색적** = test 재사용, **dev** = 선택용, 표시 없음 = 미리 정한 비교의 첫 사용.
- 약어: FDB = FinDartBench, 자체 = LLM 생성 자체 평가셋 v1(검색 134 / 수치 96), 사람 = 사람 작성 새 test(근거 있는 90 / 수치 70). `M = outputs/midterm`.

## 분할 파일 (`splits/`, `scripts/make_splits.py`로 생성)
| 파일 | 내용 |
|---|---|
| `companies.json` | 평가 10개사·사업연도 2022–2024·보고서 30건(접수번호), 학습 20개사·보고서 |
| `evalset_v1_ids.json`, `evalset_v1_1_ids.json` | 자체 평가셋 dev 50 / test 147 qid, 유형·회사·연도·정답 청크 ID (분할 규칙: `data/eval/splits.json`, seed 42) |
| `evalset_v1_test_retrieval134_qids.json` | 검색 평가 134문항 qid(순위 파일 순서) |
| `findartbench_ids.json` | FDB train/dev/test 질문·문맥·문서 ID(seed 42, 문서-문맥 묶음 단위), 문맥 → 코퍼스 정답 청크, test 검색 1,947문항 ID. **본문 없음(CC BY-NC, 재배포 금지)** |
| `human_test_v1.jsonl`, `human_test_ids.json` | 사람 test 100문항 전체(팀 작성) + ID·유형·수치 묶음·정답 청크 |
| `train_pairs_m1_ids.jsonl` | 학습 쌍 4,646개의 pair_id·회사·연도·섹션·양성/음성 청크 ID(질문·본문 없음) |
| `train_pairs_g3_subsets.json` | G3 필터 부분집합(규칙 / 규칙 + 판정 / 같은 수 무작위)의 pair_id |

겹침 검사(`scripts/check_splits.py`, 12/8 통과): 학습 20개사 ∩ 평가 10개사 = ∅, 보고서 ∩ = ∅, 학습 청크 5,065개 ∩ 세 평가셋 정답 청크 1,437개 = ∅, FDB train/dev/test 질문·문맥·문서 서로소, 자체 dev ∩ test = ∅.

## 학습 (모든 결과의 체크포인트)
| 모델 | 명령 | 입력 | 출력 | 커밋 | seed |
|---|---|---|---|---|---|
| 미세조정 KURE (M3 hard) | `$P scripts/train_embedding_m.py --neg hard` → `$P scripts/eval_m.py --encode $M/kure-m-hard emb_m_hard.npy` | `data/train/pairs_m1.jsonl` (4,646쌍) | `$M/kure-m-hard/`, `$M/emb_m_hard.npy`, `$M/train_meta_hard.json` | `df76c9c` | 42 (반복 43, 44: `scripts/seed_run.sh`, `0816494`) |
| KLUE-RoBERTa 재정렬기 | `$P scripts/train_reranker_m.py --base klue/roberta-base --tag klue` | 같은 쌍 | `$M/reranker-klue/`, `reranker_meta_klue.json` | `df76c9c` | 42 (43, 44: `seed_run.sh`) |
| bge 재정렬기 미세조정 | `$P scripts/train_reranker_m.py --base BAAI/bge-reranker-v2-m3 --tag bge` | 같은 쌍 | `$M/reranker-bge/`, `reranker_meta_bge.json` | `df76c9c` | 42 (43, 44: `scripts/i34_run.sh`, `235a745`) |
| 학습 쌍 생성 | `scripts/m1_build.py`, `m1_chunks.py` (Qwen 계열 생성, `data/train/m1_generation_config.json`) | 학습 20개사 OpenDART 원문 `data/processed/corpus_train.jsonl` | `data/train/pairs_m1.jsonl` | `df76c9c` | 42 |
| 음성 선택(none/easy/hard/hard50/section) | `scripts/midterm_run.sh` (dev 선택) | FDB dev | `$M/selection_embed.json` (hard 0.494) | `df76c9c` | 42 |

## §0 한 줄 결론
| # | 숫자 | 평가셋·n | 출처 행 |
|---|---|---|---|
| 0-1 | R@5 +15.7%p [+9.0, +22.4] | 자체 test 134 | 3-3 |
| 0-2 | +1.0%p [−1.3, +3.1] | FDB test 1,947 | 3-2 |
| 0-3 | 차이의 차이 +9.8%p [+2.5, +17.5] | FDB test 1,947 | 3-5 (사후) |
| 0-4 | +11.1%p [+3.3, +18.9], 3a "일관된 개선" | 사람 90 | 13-1 |
| 0-5 | 수치 RAG 4.2% → 95.8% | 자체 수치 96 | 5-1 |
| 0-6 | 사람 test 수치 RAG 11.4% → 54.3% (+30, p = 1.5e-08), 6계정 50.0 / 계정 확장 62.5 / 본문 1/4 | 사람 수치 70 | 13-8 |
| 0-7 | RAG 자릿수 오류 절반 / 숫자 오류 절반 | 자체 수치 96 | 5-3 |
| 0-8 | 표 원 단위 변환 RAG 5 → 7/26 | 자체 dev 수치 26 (dev) | 5-7 |
| 0-9 | 재정렬기 3a 결론 (일관된 개선 / 학습 없는 bge 대비 결론 없음) | 세 평가셋 | 13-2 |

## §3 임베딩 비교 (표 A)
| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 3-1 | 표 A FDB dev 672 열 (BM25 0.484 … 미세조정 RRF + 필터 0.807) | FDB dev 672 | `$P scripts/eval_m.py --split dev --tag embed …` (`scripts/midterm_run.sh` dev_embed), BM25 공백·Kiwi는 `$P scripts/fdb_dev_bm25.py` | `data/processed/corpus_a.jsonl`, `outputs/proposal/emb_kure_base.npy`, `$M/emb_m_hard.npy`, `splits/findartbench_ids.json` | `$M/eval_dev_embed.json`, `$M/fdb_dev_bm25.json` | `df76c9c`, BM25 `ee1b22e` | 42 | dev |
| 3-2 | 표 A FDB test 1,947 열 (0.445 / 0.615 / 0.597 / 0.615 / 0.705 / 0.714), dense +1.8%p [−2.2, +5.9] (McNemar p = 0.065), RRF + 필터 +1.0%p [−1.3, +3.1] | FDB test 1,947 | `$P scripts/eval_m.py --split test --tag final …` (`midterm_run.sh` test_final, 1회) | 같음 + `outputs/proposal/corpus_a_mapping.json` | `$M/eval_test_final.json`, `$M/rankings_test_final.json` | `df76c9c` | 부트스트랩 42 (근거 문맥 68 단위) | |
| 3-3 | 표 A 자체 dev 43 / test 134 열, dense +11.2%p [+5.2, +17.9], RRF + 필터 +15.7%p [+9.0, +22.4] | 자체 dev 43 / test 134 | `$P scripts/eval_evalset.py --file data/eval/evalset_v1.jsonl --split dev --tag v1_dev` / `--split test --tag v1_test` (`scripts/evalset_v1_run.sh`, test 1회) | `data/eval/evalset_v1.jsonl` (`splits/evalset_v1_ids.json`) | `$M/eval_evalset_v1_dev.json`, `$M/eval_evalset_v1_test.json`, `$M/rankings_evalset_v1_test.json` | `fda9995` | 부트스트랩 42 (문항) | |
| 3-4 | seed 3개 FDB test dense 0.613–0.619, RRF + 필터 0.709–0.714 | FDB test 1,947 | `bash scripts/seed_run.sh` (eval_emb_test) | seed 43/44 체크포인트 | `$M/eval_test_seeds_emb.json` | `0816494` | 42/43/44 | 사후(test 뒤 강건성) |
| 3-5 | 하위 집단 연도 있음 +8.6 / 없음 −1.3 / 차이의 차이 +9.8 [+2.5, +17.5], 회사 +7.0 / −0.6 / +7.6 [+0.7, +14.6]; RRF + 필터 연도 +4.1, 회사 +2.1 | FDB test 1,947 (608 / 1,339 / 617 / 1,330) | `$P scripts/analysis_13w.py` (저장 순위만) | `$M/rankings_test_final.json`, `src/finsight/query_meta.py` | `$M/analysis_13w.json`, 그림 `fig_subgroup` | `ee1b22e` | 42 (문맥 단위) | 사후 |
| 3-6 | 연도 모호 570/1,339, 모호하지 않은 769: dense 0.576 / 0.532, RRF + 필터 0.672 / 0.657 | FDB test | 같음 (문자 4-gram Jaccard ≥ 0.8) | 같음 + 코퍼스 | `$M/analysis_13w.json` | `ee1b22e` | — | 사후 |
| 3-7 | 그림 `fig_main_gain` | 세 평가셋 | `$P scripts/final_figures.py` | `eval_test_final.json`, `eval_evalset_v1_test.json`, `human_test/retrieval.json` | `docs/final/fig_main_gain.{png,pdf}`, `fig_numbers.json` | `5350e38` | — | |

## §4 재정렬기 비교 (표 B)
| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 4-1 | 표 B FDB test R@5 0.714 / 0.759 / 0.743 / 0.756 | FDB test 1,947 | `eval_m.py --split test --tag final … --reranker bge-zero klue-ft bge-ft` (3-2와 같은 실행) | 재정렬기 3개, 후보 20 | `$M/eval_test_final.json` | `df76c9c` | 42 | |
| 4-2 | 표 B 자체 test R@5 0.455 / 0.455 / 0.575 / 0.657, MRR@10 0.313 / 0.335 / 0.417 / 0.525, KLUE +12.0%p, bge +20.2%p | 자체 test 134 | 3-3과 같은 실행 | 같음 | `$M/eval_evalset_v1_test.json`, 그림 `fig_reranker` | `fda9995` | 42 | |
| 4-3 | 공개 KURE + RRF + 필터 + KLUE: FDB test +4.2%p [+1.3, +7.1], seed별 +4.2 / +4.1 / +4.1 | FDB test 1,947 | `bash scripts/seed_run.sh` (eval_rr_test) | KLUE seed 42/43/44 | `$M/eval_test_seeds_rr.json` | `0816494` | 42/43/44 | 사후(강건성) |
| 4-4 | FDB dev MRR 0.595 → bge-zero 0.599 / KLUE 0.573 / bge-ft 0.595 | FDB dev | `midterm_run.sh` dev_rerank, select_rerank | 같음 | `$M/eval_dev_rerank.json`, `$M/selection_rerank.json` | `df76c9c` | 42 | dev |
| 4-5 | KLUE-BERT 재정렬기 0.522 → 0.828 (v2), 바이인코더 dense 0.037 → 0.269 | 자체 test 134 (세 번째 사용) | `bash scripts/klue_bert_run.sh` → `$P scripts/eval_kluebert.py` | `klue/bert-base`, 같은 쌍 | `$M/eval_kluebert.json` | `c4ec3e4` | 42 | 탐색적(부록) |

## §5 수치 검증 (표 C)
| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 5-1 | LLM 단독 0/96, RAG 4/96, RAG + OpenDART 92/96, 근거 없는 금액 40.4% / 0.0%, 답 없는 질문 거절 13/13, +91.7%p [+85.4, +97.9] (McNemar p < 10⁻²⁴) | 자체 test 수치 96 + 답 없음 13 | `$V scripts/numeric_qa.py generate --split test` → `$P scripts/numeric_qa.py grade --split test` (1회) | `data/eval/evalset_v1.jsonl`, 문맥 `data/eval/qa_contexts_v1.jsonl`, `data/processed/financials_a.csv` (OpenDART 캐시) | `$M/qa_results_test.json`, `$M/qa_rows_test.jsonl` | `c4ec3e4` | greedy, 부트스트랩 42 | |
| 5-2 | 자릿수 무시 정답 RAG 29.2% (28/96), RAG + OpenDART 96.9% | 같음 | `$P scripts/numeric_qa_unitfree.py` (저장 답 재채점) | `$M/qa_rows_test.jsonl` | `$M/qa_unitfree.json`, `docs/f5_numeric_unitfree.md`, 그림 `fig_numeric` | `c7c81c5` | — | 사후(재채점) |
| 5-3 | RAG 답 53 = 정답 4 / 자릿수만 24 / 숫자 자체 25; RAG + OpenDART 오답 4건 = 조회 계획 오류 | 같음 | 같음 + 직접 읽기 | 같음 | `$M/qa_unitfree.json` | `c7c81c5` | — | 사후 |
| 5-4 | 단위 오표기 청크 1,016개; RAG 오답 92 중 정답 청크 top-5 + 오표기 49 (53.3%) / 정답 청크 오표기 91 / top-5 중 하나 오표기 70 | 자체 test 수치 | `$P scripts/unit_mislabel_count.py` (12/8 추가, 12/3 숫자 재현 확인) | `corpus_a.jsonl`, `corpus_a_unitfix_AB.jsonl`, `qa_rows_test.jsonl`, `qa_contexts_v1.jsonl` | 표준 출력 | 숫자 `d8e126b`, 스크립트 이 커밋 | — | 사후 |
| 5-5 | 같은 순위 + 단위 수정 본문 RAG 5 → 7/26, 답함 17 → 18, 근거 없는 금액 1/16 → 1/17, 거절 7/7 | 자체 dev 수치 26 | `FINSIGHT_CORPUS=samerank_unitfixAB $V scripts/numeric_qa.py generate --split dev` → `… $P … grade --split dev` | `data/eval/qa_contexts_v1_samerank_unitfixAB.jsonl` | `$M/qa_results_dev_samerank_unitfixAB.json`, `qa_rows_dev_samerank_unitfixAB.jsonl` | `d8e126b` | greedy | dev |
| 5-6 | 단위를 붙임 6 / 원 단위 한글 7 (정답), 비교 질문 15문항 중 0–1 | 자체 dev 수치 26 | `$V scripts/numeric_qa_norm.py generate` → `$P … grade` (`scripts/g13_run.sh`) | `data/eval/qa_contexts_v1_unitfix_AB.jsonl` | `$M/qa_norm_dev.json` | `ee1b22e` | greedy | dev |
| 5-7 | (§0) RAG 입력 정규화 dev 5 → 7/26 | 같음 | 5-6과 같음 | | | `ee1b22e` | | dev |
| 5-8 | G1 단위 버그: 단위가 틀린 청크 92, 단위 없던 청크 956 | 코퍼스 | `$P scripts/unit_audit.py` | `corpus_a.jsonl` | `docs/g1_unit_audit.md` | `3e025fa` | — | dev |

## §6 학습 쌍 필터 후 재학습 (G3, dev만)
| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 6-1 | 규칙 정밀도 0.64 / 재현율 0.39, LLM 판정 0.55 / 0.29, 둘 중 하나 0.57 / 0.58; 모호·오류 41.4 → 33.8 → 29.8% | 1차 검수 99쌍 | `$P scripts/pair_filter_select.py`, `$V scripts/pair_judge.py` (`scripts/g13_run.sh`) | `data/train/pairs_m1.jsonl`, `docs/deliverables/review_pairs_*.csv` | `$M/pair_filter_select.json`, `data/train/pairs_m1_{f,r}_{rule,judge}.jsonl` (ID: `splits/train_pairs_g3_subsets.json`) | `410bf38` (스크립트 `ee1b22e`) | 42 | dev |
| 6-2 | 표 (4,646 / 3,523 / 2,719쌍) FDB dev 672 dense MRR@10 0.491 / 0.495 / 0.492 / 0.486 / 0.495, 자체 v1.1 dev 43 v2 MRR 0.612 / 0.621 / 0.609 / 0.638 / 0.602; 기준 +0.01 미달(+0.003, −0.009) | FDB dev 672, 자체 v1.1 dev 43 | `bash scripts/g13_run.sh` (학습 15회 → `FINSIGHT_EVALSET=evalset_v1_1 $P scripts/g3_dev_eval.py`) | 필터 부분집합, `configs/kure_m_hard.yaml` 설정 | `$M/g3_dev.json`, 그림 `fig_g3_filter` | `410bf38` | 42/43/44 | dev |
| 6-3 | 필터 쌍 bge 재정렬기 v1.1 dev MRR 0.612 → 0.565 / 0.557 | 자체 v1.1 dev 43 | 같음 (rr_f_rule, rr_f_judge) | 같음 | `$M/g3_dev.json` | `410bf38` | 42 | dev |
| 6-4 | FDB 질문 중 회사·연도 없는 비율 69% | FDB test | `analysis_13w.py` | | `$M/analysis_13w.json` | `ee1b22e` | | 사후 |

## §7 오류 분석
| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 7-1 | dense 공개만 맞힘 152 vs 미세조정만 187; 152건의 미세조정 1위 다른 회사 82 / 다른 섹션 39 / 다른 연도 31; "다른 회사" 1위 17.2% → 25.2%; RRF + 필터 85 vs 104, 14.8% → 15.2% | FDB test 1,947 | `$P scripts/analysis_13w.py` | `$M/rankings_test_final.json`, 코퍼스 | `$M/analysis_13w.json`, `$M/disagree_sample.md` | `ee1b22e` | 42 (표본) | 사후 |
| 7-2 | 무작위 40건 직접 분류 15 / 5 / 11 / 6 / 1 / 2 | FDB test 표본 40 | 같음 (표본 추출) + 직접 읽기 | 같음 | `docs/deliverables/disagree_sample_80.md` | `ee1b22e` | 42 | 사후, 사람 분류 |
| 7-3 | (b) 중간 30건 11 / 8 / 5 / 4 / 2 | FDB test 30 | `$P scripts/m5_errors.py` + 직접 읽기 | `$M/rankings_test_final.json` | `$M/error_analysis_30.md` | `df76c9c` | 42 | 사후 |
| 7-4 | (c) v2 최종이 놓친 15건 6 / 3 / 4 / 2 | 자체 test 134 | v2 순위(`scripts/v2_run.sh`) + 직접 읽기 | `$M/rankings_evalset_v1_test*.json` | results.md 본문 | `d58986c` | — | 탐색적·사후 |
| 7-5 | (d) 수치 RAG 오답 모름 43 / 자릿수 24 / 숫자 25 | 자체 수치 96 | 5-2와 같음 | | `$M/qa_unitfree.json` | `c7c81c5` | | 사후 |
| 7-6 | 그림 `fig_other_company` (사람 21.1 → 51.1%, 자체 17.2 → 39.6%, FDB 17.2 → 25.2%, 필터 0 / 0 / 14.8 → 15.2%) | 세 평가셋 | `$P scripts/three_set_pairs.py` + `final_figures.py` | 저장 순위 3개(사람은 `human_test/rankings.json` analysis_dense) | `$M/three_set_pairs.json`, `human_test/summary_3a.json`, `docs/final/fig_other_company.*` | `5350e38` | — | 사후(분석용) |

## §12 12/2 추가 작업
| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 12-1 | I1·I2 dev 묶음표 (6계정 26/26, 재무 확장 3 → 6, 주요정보 2 → 6, API 밖 6), 잘못 조회 0 | 자체 dev 26 + dev 전용 20 + 서술 5 + 답 없음 7 | `bash scripts/i125_run.sh` (`numeric_qa_v2.py contexts / generate / grade`) | `data/eval/dev_ext20.jsonl`, OpenDART 캐시(120건) | `$M/qa_v2_dev.json` | `235a745` | greedy | dev |
| 12-2 | I5 점검 33/46, 13/33, 4/13, 38/46, 8/46, 43/46, 3/23, 0/39 | dev 46 | 같음 | 같음 | `$M/qa_v2_dev.json` | `235a745` | 42 (틀린 문서 표본) | dev |
| 12-3 | I3 큰 dev 표 (0.786 / 0.838 / 0.819 / 0.825, +5.2 [+2.5, +8.5] 등) | FDB train 중 평가 10개사 766문항 / 96문맥 | `bash scripts/i34_run.sh` (i3) = `$P scripts/i3_bigdev_rerank.py` | 재정렬기 seed 42/43/44 | `$M/i3_bigdev_rerank.json` | `cff385a` (스크립트 `235a745`) | 42 (표본·부트스트랩), 학습 42/43/44 | dev |
| 12-4 | I4 AutoRAG 0.921 / 0.921, Ko-StrategyQA 0.883 / 0.882, MRR −1.0%p [−1.9, −0.0] | AutoRAG 114 / Ko-StrategyQA 592 | `$P scripts/i4_out_of_domain.py` | `scripts/download_autorag.sh`, `download_kostrategyqa.py` | `$M/i4_out_of_domain.json` | `235a745` | 42 | 사후(1회 보고) |
| 12-5 | I6 2차 101쌍 κ 1.00 (15쌍), 사용 가능 56.4% [46.7, 65.7], 오류 30.7%; 200쌍 57.5% [50.6, 64.1], 모호 20.0%, 오류 22.5% | 학습 쌍 101 / 200 | `$P scripts/tally_human_review.py --dir docs/deliverables/review_round2 --no-eval --out docs/deliverables/review_round2/review_tally.md`; `$P scripts/tally_pairs_200.py` | `docs/deliverables/review_round2/review_pairs_*.csv`, `docs/deliverables/review_pairs_*.csv` | `review_round2/review_tally.md`, `review_tally_200.md` | `61f5a68` | 표본 43 (`make_review_sheets_round2.py`), Wilson CI | |
| 12-6 | I7 교차 검수 30문항 통과 18 / 수정 12 / 폐기 0, κ 1.00 | 사람 test 30 | `$P scripts/tally_human_review.py` (교차 검수 모드) | `docs/deliverables/human_test/review_eval_{A,B}.csv` | `docs/deliverables/human_test/review_tally.md` | `9df027a` | 42 (표본) | |
| 12-7 | I8 검수 16 +25.0 [+6.2, +43.9] / 미검수 118 +14.4 / 94 +17.0 / 24 +4.2 | 자체 test 134 | `$P scripts/i8_reviewed_split.py` (저장 순위만) | `$M/rankings_evalset_v1_test.json`, v1.1 점검 목록 | `$M/i8_reviewed_split.json` | `235a745` | 42 | 사후 |

## §13 사람 작성 새 test
잠금 `bc54742` → 재잠금 `d260882`(프로토콜 3a), 실행 1회 `tmux new -d -s human "bash scripts/human_test_run.sh"` (12/6). 실행 스크립트 첫 단계가 `docs/human_test_lock.sha256` 24개를 검사한다(실행 당시 파일 기준이므로 커밋 `d260882`에서 verify한다. 12/8 경로 비공개 처리로 잠금 대상 스크립트 5개가 바뀜, decisions.md 2026-12-08).

| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | 커밋 | seed | 표시 |
|---|---|---|---|---|---|---|---|---|
| 13-1 | 표 D 임베딩 +11.1 [+3.3, +18.9] / +15.7 / +1.0 → 일관된 개선 | 사람 90 / 자체 134 / FDB 1,947 | `human_test_run.sh` (retrieval → report), 자체·FDB는 `$P scripts/three_set_pairs.py` (저장 순위) | `splits/human_test_v1.jsonl`, 체크포인트, `$M/rankings_evalset_v1_test.json`, `$M/rankings_test_final.json` | `$M/human_test/retrieval.json`, `rankings.json`, `summary_3a.json`, `report.md`, `$M/three_set_pairs.json` | 실행 `5350e38` (잠금 `d260882`) | 부트스트랩 42 (사람·자체 문항, FDB 문맥) | |
| 13-2 | 표 D 재정렬기 4행 + 참고 행 (KLUE +21.1 / +11.9 / +2.9 …, bge-ft − bge-zero +17.8 / +20.1 / −0.3 …) | 같음 | 같음 | 같음 | 같음 | 같음 | 42 | |
| 13-3 | 분해표 (연도·회사 유무, 예: FDB 회사 없음 KLUE − bge-zero −3.2 [−5.8, −0.9], n 1,330) | 같음 | 같음 (`query_meta` 규칙) | 같음 | `summary_3a.json`, `three_set_pairs.json` | 같음 | 42 | 3a 규칙의 분해(설명) |
| 13-4 | 시스템별 R@5 (0.078 / 0.311 / 0.422 / 0.444 / 0.633 / 0.622 / 0.656 / 0.544)와 셀 단위 결론, McNemar | 사람 90 | `human_test_run.sh` | 같음 | `human_test/retrieval.json`, `report.md` | `5350e38` | 42 | v2 행은 탐색적 |
| 13-5 | 유형별 0.35 → 0.40 / 0.24 → 0.36 / 0.20 → 0.36 / 0.50 → 0.60; 갈린 비율 17.8%, 24–32%; CI 폭 ±7.8 ~ ±11.1 | 사람 90 | `human_test_report.py` | `retrieval.json` | `report.md` | `5350e38` | 42 | |
| 13-6 | "다른 회사" 1위 비율 표 | 세 평가셋 | 7-6과 같음 | | | `5350e38` | | 사후(분석용) |
| 13-7 | 오류 50건: 회사 0 / 연도 0 / 섹션 25 (일반 섹션 19, 연결·별도 2) / 기타 25 (비교형 14, 단일·서술 11) | 사람 오류 50 | 시트 생성 `human_test_report.py`, 집계 `$P scripts/errors50_tally.py` | `docs/deliverables/human_test/errors50.xlsx` (팀 분류) | 표준 출력 | 시트 `5350e38`, 분류 `61f5a68`, 집계 스크립트 이 커밋 | 42 (오류 표본) | 사후 |
| 13-8 | 표 E 수치: LLM 단독 0, RAG 8, RAG + OpenDART 38 (54.3%), 보조 9, 중간 방식 18; 묶음별 17/34, 20/32, 1/4; McNemar +30 (p = 1.5e-08), +8 (p = 0.008), +1 (p = 1.0); 채점 방식별 23/37, 14/21, 1/12 | 사람 수치 70 | 생성 `human_test_run.sh` (numeric_gen, 12/6 1회) → 채점 `$P scripts/human_test_numeric_key.py grade` (12/7 1회) | `human_test/numeric_raw.jsonl`, `contexts.jsonl`, 채점 키 `docs/deliverables/human_test/numeric_answer_key.xlsx` (sha256 `672c7fc8…2fee`) | `$M/human_test/numeric_key.json` | 규칙 `3b46a01`, 결과 `86bc093` | greedy | |
| 13-9 | RAG 점검: 검색과 읽기 7/50, 1/20; 틀린 문서 거부 66/70 (지어냄 4); 근거 없는 금액 6/68 | 사람 수치 70 | 틀린 문서 67문항 생성 `$V scripts/human_test_numeric_key.py wrongdoc_gen` (12/7 1회) + 위 채점 | 같음 + 코퍼스 | `human_test/wrongdoc_rest.jsonl`, `numeric_key.json` | `bbd22c2`, `86bc093` | 42 (틀린 문서 표본) | |
| 13-10 | 답 없는 질문 거절 10/10 ×3, OpenDART 잘못 조회 0/10 | 사람 답 없음 10 | `human_test_run.sh` (numeric_grade) | `numeric_raw.jsonl` | `human_test/numeric.json` | `5350e38` | greedy | |
| 13-11 | 발표 예문 3개 (human-056, 067, 060) | 사람 3문항 | `$P scripts/examples_human.py` (저장 순위만) | `human_test/rankings.json`, 코퍼스 | `docs/final/examples_human.md` | `ebf5d7b` | — | 사후 |

## 보고서 보완 분석 H1–H5 (모두 사후, `docs/final/report_addenda.md`·`.json`, 12/15–12/17)
저장된 순위·답변만 다시 읽는다(H1의 BM25 + 필터·dense + 필터 순위는 저장된 BM25 점수와 dense 캐시로 새로 만듦, H4는 생성을 다시 함). bootstrap 1,000회, seed 42(사람·자체 test는 문항, FinDartBench는 근거 문맥 68개 단위). 커밋: 12/17 로컬 커밋(`git log -- docs/final/report_addenda.md`).

| # | 숫자 | 평가셋·n | 스크립트·명령 | 입력 | 출력 | seed · bootstrap | 표시 |
|---|---|---|---|---|---|---|---|
| A-H1 | BM25 필터 없음 0.078 / + 필터 0.300 / dense + 필터 0.278·0.456, 짝지은 차이(+22.2 [+14.4, +31.1] 등), top-5 회사·연도 위치, 완화 판정(BM25 4/83, 파인튜닝 KURE 0.422 → 0.567) | 사람 90 | `$P scripts/addenda_h1_h2.py` → `$P scripts/addenda_h1_extra.py` | `$M/human_test/rankings.json`, `data/eval/human_test_v1.jsonl`, `$M/cache_v2/`(BM25·dense 점수), 코퍼스, 채점 키 | `$M/addenda/h1.json`, `h1_extra.json`, `rankings_h1.json` | 42 · 1,000 | 사후 |
| A-H2 | 리랭킹 효과·학습 효과 R@5(슬라이드 9칸 재현)와 MRR@10 | 사람 90 / 자체 134 / FDB 1,947 | `$P scripts/addenda_h1_h2.py` (h2) | `$M/human_test/rankings.json`, `$M/rankings_evalset_v1_test.json`, `$M/rankings_test_final.json` | `$M/addenda/h2.json`, 그림 `fig_reranker_split` | 42 · 1,000 | 사후 재계산 |
| A-H3 | RAG 오답 20건 분류(거부 12, 단위 3, 열 2, 행·연결/별도·계산 각 1), OpenDART 8/20 | 사람 수치 43 중 표본 20 | `$P scripts/addenda_h3_h5.py` (표본 추출 + AI 보조 1차 분류, 팀 검수 `$P scripts/addenda_review_xlsx.py` → `docs/deliverables/review_h3_h5.xlsx`) | `$M/human_test/numeric_raw.jsonl`, `contexts.jsonl`, `numeric_key.json` | `$M/addenda/h3.json` | 표본 42 | 사후 |
| A-H4 | 3회 반복: RAG 70/70 같음, RAG + OpenDART 65/70 같음, 정답 8/8/8 · 38/39/38, 섞기·한 문항씩 | 사람 수치 70 | `CUDA_VISIBLE_DEVICES=<GPU> $V scripts/addenda_h4.py gen r1` (r2, r3, shuffle, single) → `$P scripts/addenda_h4.py grade` | 같음 + `data/processed/financials_a.csv`, OpenDART 캐시 | `$M/addenda/h4_*.jsonl`, `h4.json` | vLLM 엔진 42, greedy, shuffle seed 1 | 사후 (`numeric_qa_v2.py`는 커밋 `ccb4b84` 판) |
| A-H4b | 코드 수정 후 RAG + OpenDART 39/70 (12/6 38/70), RAG 8/70 | 사람 수치 70 | `$P -m pytest -q tests/test_pick_account.py` → `$V scripts/addenda_h4.py gen fixed` → `$P scripts/addenda_h4.py grade_fixed` | 같음 | `$M/addenda/h4_fixed.jsonl`, `h4_fixed.json` | 엔진 42, greedy · 1,000 | 사후, 코드 수정 후 (헤드라인 38 유지) |
| A-H5 | 유형별 검색 R@5·수치 정답률과 짝지은 차이, 회사+값 12문항 원인(조회 안 함 8), 채점 규칙 영향(RAG 8 → 12, RAG + OpenDART 38 → 43) | 사람 90 / 70 / 10 | `$P scripts/addenda_h3_h5.py`, `$P scripts/addenda_grading_check.py` | 위와 같음 | `$M/addenda/h5.json`, `grading_check.json` | 42 · 1,000 | 사후 (판정은 AI 보조 1차 판정, 팀 검수) |
| A-H6 | 모델·설정표(음성 2,155 / 2,491, 리랭커 16,093행 등) | 학습 쌍 4,646 | `$P scripts/addenda_h3_h5.py` (h6_counts) | `data/train/pairs_m1.jsonl`, `outputs/midterm/*_meta_*.json`, 로그 | `$M/addenda/h6_counts.json` | — | |
| A-문서 | `report_addenda.md`·`.json` | — | `$P scripts/addenda_build.py` (위 결과를 모아 표를 만듦) | `$M/addenda/*.json` | `docs/final/report_addenda.{md,json}` | — | |
| A-그림 | 그림 7개(16 cm / 8 cm, 9 pt) | 각 그림 캡션 | `$P scripts/final_figures.py` | 위 행들의 출력 + `$M/addenda/h2.json` | `docs/final/fig_*.{png,pdf}`, `fig_numbers.json` | — | |

## 새로 받은 레포에서 점검 (2026-12-20)
README 순서대로 새 clone과 새 가상환경을 만들고, 기존 `data/`·`outputs/`를 `scripts/link_data.sh`로 연결해 돌렸다.
| 점검 | 결과 |
|---|---|
| `pytest -q`, `scripts/check_splits.py` | 54개 통과, 겹침 0 (`data/` 없이도 통과) |
| GPU 없이: A-H1·A-H2, 13-1·13-2(자체·FDB), 13-7, 13-8 채점 | 저장된 결과 JSON과 완전히 같음 (13-7은 표의 숫자와 같음) |
| 13-4 사람 test 검색, 점수 캐시 없이 GPU로 | 8개 시스템 모두 90문항의 상위 10개 순위가 같음 |
| A-H4b RAG·RAG + OpenDART 생성 | 정답 8/70, 39/70으로 같음. 답 문장은 단독 실행이면 70/70, 서버가 바쁘면 43/70 같음 |
| 학습(파인튜닝 KURE, KLUE-RoBERTa 리랭커, seed 42) | 쌍 수·step 수가 같고 마지막 loss가 비슷함(0.620 → 0.626, 0.273 → 0.274). **가중치 파일은 비트 단위로 같지 않다.** 다시 학습한 모델은 test로 평가하지 않았다 |
| 2절의 데이터 생성 전체(원문 내려받기부터) | 실행하지 않음. 스크립트의 입출력으로 순서만 확인 |
