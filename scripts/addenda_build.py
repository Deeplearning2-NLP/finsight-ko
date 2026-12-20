"""Build docs/final/report_addenda.md and .json (H1-H6, post-hoc, 12/15) from outputs/midterm/addenda/*.json, so the
tables are not typed by hand. Order: addenda_h1_h2.py, addenda_h1_extra.py, addenda_h3_h5.py, addenda_grading_check.py,
addenda_h4.py (gen x5, grade), this script.  Usage: .venv/bin/python scripts/addenda_build.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "outputs/midterm/addenda"
J = lambda n: json.loads((A / f"{n}.json").read_text(encoding="utf-8"))  # noqa: E731
h1, hx, h2, h3, h4, h5, h6, gc, hf = (J(n) for n in ("h1", "h1_extra", "h2", "h3", "h4", "h5", "h6_counts", "grading_check", "h4_fixed"))


def s(v):
    return f"{100 * v:+.1f}".replace("-", "−")


def d(e):
    lo, hi = e["ci95"]
    t = f"{s(e['diff'])}%p [{s(lo)}, {s(hi)}]"
    return t + (" 확인하지 못함" if lo <= 1e-12 and hi >= -1e-12 else "")


def cut(t, n):
    t = " ".join(str(t).split()).replace("|", "/")
    return t[:n] + ("…" if len(t) > n else "")


L = []
w = L.append
w("""# 최종 보고서 보완 분석 H1–H6 (사후, 2026-12-15, 12/17 갱신)

- 모든 분석은 **사후 분석**이다. 사람 작성 새 test의 헤드라인 숫자(+11.1%p, 38/70 등)는 바꾸지 않았다.
- 저장된 순위·답변을 다시 읽었다. 새로 만든 것은 H1의 "BM25 + 필터"와 "dense + 필터" 순위, H4의 반복 생성뿐이다.
- 차이는 같은 문항 짝지은 bootstrap 1,000회(seed 42) 95% CI다(보고서 전체와 같은 설정, 12/17 통일). FinDartBench만 근거 문맥 68개 단위로 뽑는다. CI가 0을 포함하면 "확인하지 못함"으로 적는다.
- 숫자 전체: `docs/final/report_addenda.json`. 만든 코드: `scripts/addenda_*.py`.

## H1. Kiwi BM25 0.078의 원인 (사후)

**한 줄 결론:** 0.078은 회사·연도 필터 없이 잰 값이다. 같은 필터를 켜면 BM25는 0.300으로, 공개 KURE + RRF + 필터(0.311)와 R@5 차이를 확인하지 못한다(MRR@10은 공개 KURE 쪽이 6.8%p 높다). 파인튜닝 KURE의 이득은 필터를 켠 BM25와 비교해도 남는다.

### H1-1. 시스템별 점수 (사후, 사람 test, n = 90)
| 시스템 | R@5 (맞힌 수) | MRR@10 | 단일 수치 (20) | 연도 비교 (25) | 기업 비교 (25) | 서술 (20) |
|---|---|---|---|---|---|---|""")
N1 = {"Kiwi BM25": "Kiwi BM25 (필터 없음, 기존 값 재현)", "미세조정 KURE dense + 필터": "파인튜닝 KURE dense + 필터 (RRF 없음)",
      "공개 KURE dense + 필터": "공개 KURE dense + 필터 (RRF 없음)", "미세조정 KURE + RRF + 필터": "파인튜닝 KURE + RRF + 필터 (참고)",
      "공개 KURE + RRF + 필터": "공개 KURE + RRF + 필터 (참고)", "+ KLUE-RoBERTa 재정렬기": "+ KLUE 리랭커 (참고)"}
for n, v in h1["systems"].items():
    w(f"| {N1.get(n, n)} | {v['R@5']:.3f} ({v['hits']}/90) | {v['MRR@10']:.3f} | " + " | ".join(str(a) for a, _ in v["by_type_R@5"].values()) + " |")
w("""
### H1-2. 짝지은 차이 (사후, 사람 test, n = 90)
| 비교 (뒤 − 앞) | R@5 차이 [95% CI] | MRR@10 차이 [95% CI] |
|---|---|---|""")
for e in h1["paired"]:
    nm = lambda x: x.replace("미세조정", "파인튜닝") + (" (필터 없음)" if x == "Kiwi BM25" else "")  # noqa: E731
    w(f"| {nm(e['b'])} − {nm(e['a'])} | {d(e['R@5'])} | {d(e['MRR@10'])} |")
t, r = h1["top5_location"], h1["bm25_best_gold_rank"]
g = hx["numeric 70"]["gold"]
w(f"""
### H1-3. 정답 판정 방식 (코드 기준)
- `scripts/eval_corpus_a_diagnostics.py`의 `hits`: `bool(set(r[:k]) & g)`. **top-5 청크 ID 중 하나라도 정답 청크 ID 목록(`gold_chunk_ids`)에 있으면 맞음**이다.
- 청크 ID는 글자까지 같아야 한다. 같은 숫자가 적힌 다른 청크(요약재무정보, 다음 해 보고서의 전기 열 등)는 오답으로 센다.
- 기업 비교 문항은 두 회사 근거가 모두 목록에 있지만, 한 회사 것만 찾아도 맞음이다.
- MRR@10은 상위 10개에서 처음 나온 정답 청크 순위의 역수다. 상위 10개에 없으면 0이다.

### H1-4. 왜 낮은가 (사후, 사람 test, n = 90)
| 확인한 것 | 필터 없음 BM25 | BM25 + 필터 |
|---|---|---|
| 후보 청크 수 | 34,427 | 중앙값 {h1['filter_candidates']['median']:,.0f} |
| top-5 청크 중 정답과 같은 회사 비율 | {100 * t['Kiwi BM25']['chunk_share_gold_company']:.1f}% | {100 * t['Kiwi BM25 + 필터']['chunk_share_gold_company']:.1f}% |
| top-5 청크 중 정답과 같은 회사·연도 비율 | {100 * t['Kiwi BM25']['chunk_share_gold_company_year']:.1f}% | {100 * t['Kiwi BM25 + 필터']['chunk_share_gold_company_year']:.1f}% |
| top-5에 정답 회사·연도 청크가 하나도 없는 문항 | {t['Kiwi BM25']['items_no_gold_company_year_in_top5']}/90 | {t['Kiwi BM25 + 필터']['items_no_gold_company_year_in_top5']}/90 |
| 가장 높은 정답 청크의 순위 (중앙값) | {r['median_no_filter']:.0f}위 | {r['median_filter']:.1f}위 |

- 청크 본문에는 회사명이 거의 없다. 수치 70문항의 정답 청크 {g['chunks']}개 중 {g['table']}개가 표이고, 본문에 회사명이 있는 것은 **{g['company_name']}개**뿐이다. 질문의 회사명 단어가 정답 표와 맞지 않는다.
- 반대로 회사명이 자주 나오는 일반 섹션(임직원, 주주, 연혁, 보수, 배당 등)이 점수를 얻는다. 수치 70문항에서 BM25 1위가 이런 섹션인 문항은 {hx['numeric 70']['Kiwi BM25']['top1_general_section']}개다.

### H1-5. 판정 완화 검사 (사후, 사람 test, n = 90)
같은 내용 = 문자 5-gram Jaccard ≥ 0.8, 또는 정답 숫자(1,000 이상, 원·천원·백만원·억원 표기)나 정답 문자열을 그대로 포함.

| 시스템 | 놓친 문항 | 그중 top-5에 같은 내용 | Jaccard로 | 정답 숫자로 | 같은 회사·연도 | 같은 회사·다른 연도 | 다른 회사만 | R@5 (원래 → 완화) | 변화 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|""")
for n, v in h1["relaxed"].items():
    w(f"| {n.replace('미세조정', '파인튜닝').replace('재정렬기', '리랭커')} | {v['missed']} | {v['missed_with_same_content']} | {v['by_jaccard']} | {v['by_answer']} | {v['same_company_year']} | "
      f"{v['same_company_other_year']} | {v['other_company_only']} | {v['R@5']:.3f} → {v['R@5_relaxed']:.3f} | {d(v['change'])} |")
rp = list(h1["relaxed_paired"].values())
w(f"""
- BM25가 놓친 83문항 중 완화해도 맞는 것은 4문항이다. "다른 회사" 2건을 읽어 보니 human-020은 기아 보고서의 최대주주(현대자동차) 재무표라 실제 정답 숫자이고, human-043은 SK하이닉스 배당금 1,200원이 우연히 같은 것이다. 이 1건을 빼면 완화 R@5는 0.111이다.
- 파인튜닝 KURE + RRF + 필터는 0.422 → 0.567로 더 많이 오른다. 완화로 맞게 된 13문항은 같은 회사의 요약재무정보·경영진단·연결재무제표의 다른 청크나 다음 해 보고서를 가져온 경우다. **지금 R@5는 청크 ID 기준이라 실제 검색 성능을 낮게 잡는다.**
- 완화 판정에서도 순서는 같다: 파인튜닝 − 공개 {d(rp[0])}, KLUE 리랭커 − 파인튜닝 {d(rp[2])}.
- 한계: 차이·비율만 정답인 문항(예: human-002, 026)은 구성 숫자가 정답에 없어 완화 판정에 잘 걸리지 않는다. 수치 70문항 중 찾을 숫자가 하나라도 있는 것은 {h1['relaxed_items_with_figures']['with_searchable_figure']}문항이다.

### 보고서에 넣을 문장 초안
> 사람 작성 test에서 Kiwi BM25의 R@5가 0.078로 낮은 가장 큰 이유는 비교 조건이다. 이 값만 회사·연도 필터 없이 전체 34,427개 청크에서 잰 것이고, 같은 필터를 켜면 0.300으로 오른다(+22.2%p [+14.4, +31.1]). 사업보고서 청크는 대부분 표이고 본문에 회사명이 거의 없어(수치 문항 정답 청크 145개 중 4개), 필터가 없으면 질문의 회사명은 정답 표가 아니라 회사명이 자주 나오는 임직원·주주 섹션을 끌어올린다. 실제로 90문항 중 33문항은 top-5에 정답 회사·연도의 청크가 하나도 없었다. 판정을 완화해 정답 숫자가 적힌 다른 청크까지 인정해도 0.122에 그쳐, 청크 ID 기준의 엄격한 판정이 주된 이유는 아니다. 필터를 켠 BM25는 공개 KURE + RRF + 필터(0.311)와 R@5 차이를 확인하지 못했고, 파인튜닝 KURE + RRF + 필터(0.422)는 필터를 켠 BM25보다 +12.2%p [+3.3, +21.1] 높았다.

## H2. 리랭커 분해 표 확인 (사후 재계산)

**한 줄 결론:** 슬라이드의 9칸이 저장된 순위에서 **모두 그대로 재현된다**(bootstrap 1,000회, seed 42). 그림: `fig_reranker_split`.

### H2-1. R@5 차이 [95% CI] (사후 재계산)
| 효과 | 사람 test (n = 90) | 자체 test (n = 134) | FinDartBench test (n = 1,947) |
|---|---|---|---|""")
P2 = list(next(iter(h2.values())))
for p in P2:
    w(f"| {p} | " + " | ".join(d(h2[x][p]["R@5"]) for x in h2) + " |")
w("""
### H2-2. MRR@10 차이 [95% CI] (사후)
| 효과 | 사람 test (n = 90) | 자체 test (n = 134) | FinDartBench test (n = 1,947) |
|---|---|---|---|""")
for p in P2:
    w(f"| {p} | " + " | ".join(d(h2[x][p]["MRR@10"]) for x in h2) + " |")
w("""
### H2-3. 슬라이드 값과 비교 (R@5)
- 9칸 모두 슬라이드 값과 소수 첫째 자리까지 같다(스크립트에서 assert로 확인).""")
SL = [["+2.2 [−5.6, +12.2]", "+0.0 [−8.2, +8.2]", "+4.5 [+2.0, +7.3]"], ["+18.9 [+8.9, +30.0]", "+11.9 [+3.7, +20.1]", "−1.6 [−4.0, +0.7]"],
      ["+17.8 [+7.8, +26.7]", "+20.1 [+11.9, +27.6]", "−0.3 [−2.5, +1.7]"]]
f = lambda e: f"{s(e['diff'])} [{s(e['ci95'][0])}, {s(e['ci95'][1])}]"  # noqa: E731
for p, sl in zip(P2, SL):
    for x, v in zip(h2, sl):
        assert f(h2[x][p]["R@5_1000"]) == v, (p, x)
        assert f(h2[x][p]["R@5"]) == v, (p, x)
w("""
- 주의: FinDartBench의 MRR@10에서는 KLUE(학습)가 학습 없는 bge보다 **낮고 CI가 0을 포함하지 않는다.** R@5만 적으면 "차이 확인 못 함"으로 보이므로 보고서에 함께 적는 것이 맞다.

### 보고서에 넣을 문장 초안
> 리랭커의 이득을 "리랭킹 자체"와 "학습"으로 나누면, 회사·연도가 있는 사람 test와 자체 test에서는 학습 효과가 컸고(KLUE +18.9, +11.9%p) 학습 없는 리랭커의 효과는 확인하지 못했다. FinDartBench에서는 반대로 학습 없는 bge가 +4.5%p [+2.0, +7.3] 올렸고 학습의 추가 이득은 확인하지 못했다. 같은 평가셋의 MRR@10에서는 KLUE 리랭커가 학습 없는 bge보다 3.0%p 낮았다. 우리 학습 쌍이 회사·연도가 드러난 질문에 맞춰 효과를 냈다고 볼 수 있으나, 원인을 따로 실험하지는 않았다.

## H3. 정답 청크를 받고도 RAG가 틀린 이유 (사후)
""")
c = h3["counts"]
w(f"""**한 줄 결론:** 20건 중 {c['⑥ 답 거부']}건이 **답 거부**이고 그중 11건이 기업 비교다. 거부 {c['⑥ 답 거부']}건 중 {h3['refusal_with_figures']}건은 필요한 숫자가 문맥에 다 있었고, {h3['refusal_without_figures']}건은 한 회사 숫자가 문맥에 없었다.

- 대상: 정답 청크가 top-5에 있는 50문항 중 RAG가 틀린 43문항. seed 42로 20건을 뽑았다.
- 분류: AI 보조 1차 분류, 팀 검수(시트 `docs/deliverables/review_h3_h5.xlsx`, 12/17 배포). 질문, 팀 정답, RAG 답, LLM에 실제로 들어간 문맥(청크당 앞 3,000자)을 읽고 정했다.

### H3-1. 분류별 건수 (사후, 사람 test 수치 문항 중 표본, n = 20)
| 분류 | 건수 | RAG + OpenDART 정답 |
|---|---|---|""")
full = {"①": "① 표에서 행을 잘못 고름", "②": "② 열(연도·당기/전기)을 잘못 고름", "③": "③ 연결/별도 혼동", "④": "④ 단위 오류", "⑤": "⑤ 계산 오류", "⑥": "⑥ 답 거부", "⑦": "⑦ 기타"}
for k, v in c.items():
    w(f"| {full[k[0]]} | {v} | {sum(x['opendart_correct'] for x in h3['rows'] if x['label'] == k)} |")
w(f"| **합계** | **20** | **{h3['opendart_correct']}** |")
w(f"""
- 같은 20건에서 RAG + OpenDART는 {h3['opendart_correct']}건을 맞혔다. 채점 규칙 때문에 오답 처리된 human-001, 003을 답 문장으로 판정하면 10건이다(H5-4).
- 43문항 전체로 보면 RAG가 답을 거부한 것은 {h3['pool43_refused']}건이고, RAG + OpenDART는 {h3['pool43_opendart_correct']}건을 맞혔다.

### H3-2. 20건 표 (사후)
| 문항 | 질문 | 정답 | RAG 답 | 분류 | 근거 | OpenDART |
|---|---|---|---|---|---|---|""")
for x in h3["rows"]:
    w(f"| {x['qid'][-3:]} | {cut(x['question'], 60)} | {cut(x['answer'], 70)} | {cut(x['rag_answer'], 80)} | {x['label']} | {x['evidence']} | {'O' if x['opendart_correct'] else 'X'} |")
w("""
### 보고서에 넣을 문장 초안
> 정답 청크를 top-5로 받고도 RAG가 틀린 43문항 중 20문항을 뽑아 읽었다. 12건은 답을 거부했고 그중 11건이 기업 비교 질문이었다. 거부한 12건 중 8건은 필요한 숫자가 문맥에 모두 있었는데도(이 중 7건이 기업 비교) 정보가 없다고 답했고, 4건은 한 회사의 숫자가 문맥에 없었다. 나머지 8건은 단위 환산 3건, 연도 열 선택 2건, 행 선택·연결/별도·불필요한 계산이 각 1건이었다. 표본이 작아 비율이 아니라 유형을 보이는 결과다.

## H4. 같은 질문에 답이 바뀌는가 (사후)
""")
R, O = h4["RAG"], h4["RAG + OpenDART"]
w(f"""**한 줄 결론:** 같은 설정으로 3회 다시 돌리면 RAG 답은 70문항 모두 글자까지 같았다. RAG + OpenDART는 {O['same_text_3']}/70이 같았고 정답 여부는 {O['same_correct_3']}/70이 같았다. 바뀐 1건의 원인은 LLM이 아니라 **우리 조회 코드의 동점 처리 버그**다.

### H4-1. 디코딩 설정 (코드와 실행 기록에서 확인)
| 항목 | 값 |
|---|---|
| 모델 | LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct |
| temperature / max_tokens | 0.0 (greedy) / 512 |
| top_p | 코드에서 지정하지 않음 → vLLM 기본값 1.0 (greedy라 영향 없음) |
| seed | 엔진 seed 42, 요청별 seed는 지정하지 않음 |
| vLLM / dtype / 최대 길이 | {h4['meta']['r1']['vllm']} / bfloat16 / 8,192 |
| GPU | {h4['meta']['r1']['gpu']} 1장 |

### H4-2. 반복 실행 (사후, 사람 test 수치 문항, n = 70)
| | RAG | RAG + OpenDART |
|---|---|---|
| ① 답 문자열이 3회 모두 같음 | {R['same_text_3']}/70 (100%) | {O['same_text_3']}/70 ({100 * O['same_text_3'] / 70:.1f}%) |
| ② 정답 여부가 3회 모두 같음 | {R['same_correct_3']}/70 (100%) | {O['same_correct_3']}/70 ({100 * O['same_correct_3'] / 70:.1f}%) |
| ③ 회차별 정답 수 (1 / 2 / 3회) | {' / '.join(str(R['correct'][k]) for k in ('r1', 'r2', 'r3'))} | {' / '.join(str(O['correct'][k]) for k in ('r1', 'r2', 'r3'))} |
| 12/6 저장 결과의 정답 수 | {R['correct']['12/6']} | {O['correct']['12/6']} |
| 참고: 문항 순서를 섞은 1회 — 정답 수 / 1회차와 답 문자열이 같은 문항 | {R['correct']['shuffle']} / {R['same_text_vs_r1']['shuffle']} | {O['correct']['shuffle']} / {O['same_text_vs_r1']['shuffle']} |
| 참고: 한 문항씩 넣은 1회 — 정답 수 / 1회차와 답 문자열이 같은 문항 | {R['correct']['single']} / {R['same_text_vs_r1']['single']} | {O['correct']['single']} / {O['same_text_vs_r1']['single']} |

- 3회는 매번 새 프로세스로, 12/6과 같은 80문항(답 없는 질문 10 포함) 묶음을 넣었다. OpenDART는 저장된 표만 읽었고 호출은 없다.
- 3회에서 문장이 달라진 5문항은 027, 033, 035, 043, 061이다. 035와 061은 아래 조회 코드 때문이고, 나머지 3문항은 정답 여부가 같다.
- **같이 처리하는 문항 구성이 바뀌면 문장은 바뀐다.** 순서를 섞거나 한 문항씩 넣으면 RAG 답의 약 3분의 1이 글자가 달라진다. 정답 수는 8 → 9로 1문항만 바뀐다(human-047).
- **서버가 바쁠 때도 바뀐다(12/20 재현 점검).** 새로 받은 레포에서 같은 명령을 단독으로 돌리면 RAG 답이 12/6과 70/70 같았지만, 다른 GPU 작업 3개와 동시에 돌리면 43/70만 같았다. vLLM이 동시에 묶는 질문 구성이 달라지기 때문으로 본다. 정답 수는 두 경우 모두 RAG 8, RAG + OpenDART 39(코드 수정 후)로 같았다.
- **조회 코드의 버그:** `scripts/numeric_qa_v2.py`의 `find_metric`은 질문에 나온 가장 긴 계정명을 집합(set)에서 고른다. "당기순이익"과 "비지배지분"이 모두 다섯 글자라 동점이면 파이썬 해시 순서로 정해져 실행마다 달라진다. "비지배지분까지 포함한 당기순이익"을 묻는 질문에서 생긴다.
  - 해시 시드 20개로 조회만 다시 해 보면 human-061은 15번 틀린 계정, 5번 맞는 계정을 골랐다. human-035도 조회가 바뀌지만 어느 쪽이든 오답이다.
  - 그래서 수정 전 코드의 주 결과는 실행에 따라 **38 또는 39**였다. 보고 값은 12/6 실행의 38을 유지한다.

### H4-3. 사후, 코드 수정 후 (12/15)
- `pick_account`로 고쳤다: ① 질문에 온전한 단어(조사 제거, 이어진 단어 포함)로 나온 계정명 우선 ② 긴 이름 ③ 사전순. 테스트 `tests/test_pick_account.py`(입력 순서·해시 시드와 무관한지 확인).
- 해시 시드 12개 × 사람 test 80문항·dev 70문항으로 조회만 다시 하면 새 코드는 모든 시드에서 같은 값을 냈다. 수정 전과 달라진 문항은 human-035(조회 → 조회 안 함)와 human-061(비지배지분 → 당기순이익) 둘뿐이고, dev 문항은 하나도 바뀌지 않았다.
- 사람 test 수치 70문항 RAG + OpenDART 1회 재실행(12/6과 같은 80문항 묶음, GPU 1장): **{hf['correct']['RAG + OpenDART']}/70**(12/6 38/70), RAG {hf['correct']['RAG']}/70. 바뀐 문항은 human-061 하나다. RAG + OpenDART − RAG = {d(hf)}.
- **헤드라인 38/70은 바꾸지 않는다.** test를 본 뒤 고친 코드라 사후 결과로만 적는다.

### 보고서에 넣을 문장 초안
> 답변 LLM은 temperature 0으로 생성했다. 사람 test 수치 70문항을 같은 설정으로 3회 다시 돌렸을 때 RAG의 답은 모두 글자까지 같았고, RAG + OpenDART는 70문항 중 65문항이 같았다. 정답 수는 RAG 8/8/8, RAG + OpenDART 38/39/38이었다. 바뀐 1문항은 LLM이 아니라 계정명 길이가 같을 때 순서가 정해지지 않는 조회 규칙 때문이었다. 함께 처리하는 질문 구성이나 서버 부하가 달라지면 답 문장은 달라질 수 있으나(부하가 있을 때 70문항 중 43문항만 같음) 정답 수 변화는 1문항 이내였다.

## H5. 질문 유형별로 보기 (사후)

**한 줄 결론:** 기업 비교에서 RAG는 25문항을 모두 틀렸고 RAG + OpenDART는 11문항을 맞혔다. "더 큰 회사 + 값" 12문항에서 1개만 맞은 주된 이유는 비교를 못해서가 아니라 **조회를 시작하지 않아서(8건)**다.

### H5-1. 유형별 검색 R@5와 수치 정답률 (사후, 사람 test, 검색 n = 90 / 수치 n = 70 / 답 없음 n = 10)
| 유형 | 공개 KURE + 필터 | 파인튜닝 KURE + 필터 | + KLUE 리랭커 | LLM 단독 | RAG | RAG + OpenDART |
|---|---|---|---|---|---|---|""")
for k, v in h5["retrieval"].items():
    n = v["n"]
    c1 = [f"{v[x]}/{n} ({v[x] / n:.2f})" for x in ("공개 KURE + 필터 (RRF)", "파인튜닝 KURE + 필터 (RRF)", "+ KLUE 리랭커")]
    u = h5["numeric"].get(k)
    c2 = [f"{u[x]}/{u['n']} ({100 * u[x] / u['n']:.0f}%)" for x in ("LLM 단독", "RAG", "RAG + OpenDART")] if u else ["—"] * 3
    if k == "전체":
        w(f"| 답 없음 (거부가 정답) | — | — | — | " + " | ".join(f"{h5['unanswerable'][x]}/10 거부" for x in ("LLM 단독", "RAG", "RAG + OpenDART")) + " |")
    w(f"| {'**전체**' if k == '전체' else k} | " + " | ".join(c1 + c2) + " |")
w("""
- 검색 세 열은 모두 RRF + 회사·연도 필터를 쓴 조건이다(헤드라인과 같은 시스템). RRF 없는 값은 H1-1에 있다.
- RAG와 RAG + OpenDART에 들어간 문맥은 이 세 검색이 아니라 "v2 최종"의 top-5다.

### H5-2. 유형별 짝지은 차이 [95% CI] (사후, 사람 test)
| 유형 | n (검색) | 파인튜닝 − 공개, R@5 | KLUE 리랭커 − 파인튜닝, R@5 | n (수치) | RAG + OpenDART − RAG, 정답률 |
|---|---|---|---|---|---|""")
for k, v in h5["retrieval"].items():
    u = h5["numeric"].get(k)
    w(f"| {k} | {v['n']} | {d(v['파인튜닝 - 공개'])} | {d(v['KLUE - 파인튜닝'])} | {u['n'] if u else '—'} | {d(u['RAG+OpenDART - RAG']) if u else '—'} |")
w("""
- 유형별 n이 20–25라 CI가 넓다. CI 끝이 정확히 0.0인 칸도 0을 포함하므로 "확인하지 못함"으로 적었다.

### H5-3. 기업 비교 "더 큰 회사 + 값" 12문항 (사후, RAG + OpenDART 주 결과, 정답 1/12)
| 문항 | 질문 | 원인 | 설명 |
|---|---|---|---|""")
for x in h5["company_value_12"]:
    w(f"| {x['qid'][-3:]} | {cut(x['question'], 70)} | {x['cause']} | {x['note']} |")
w("""
| 원인 | 건수 |
|---|---|
| 정답 | 1 |
| 조회 값과 답이 맞는데 자동 회사 판정이 놓침 | 2 |
| 조회 안 함: 질문에 "얼마·몇·차이·금액" 같은 단어가 없어 숫자 질문으로 보지 않음 | 8 |
| 조회했으나 OpenDART에 값이 없음 (연구개발비 총액) | 1 |
| 조회 값은 맞고 LLM이 비교 문장을 틀림 | 0 |

- 조회만 되면 비교는 파이썬이 계산하므로 틀리지 않았다. 고칠 곳은 LLM이 아니라 숫자 질문인지 정하는 규칙(`NUMERIC_INTENT`)이다. 지금 고치면 test를 보고 고치는 것이라 한계와 향후 과제로 적는 것이 맞다.

### H5-4. 채점 규칙의 영향 (사후, 사람 test 수치 문항, n = 70)
| 방식 | 12/7 채점 규칙 (보고 값) | 답 문장을 읽어 판정 (AI 보조 1차 판정) | 더해지는 문항 |
|---|---|---|---|
| RAG | 8 (11.4%) | 12 (17.1%) | 028, 033, 037, 047 (답 문장은 맞고 key_value에 "백만원" 단위가 빠짐) |
| RAG + OpenDART | 38 (54.3%) | 43 (61.4%) | 026, 032, 046 (증감률 답은 맞는데 규칙이 증감액을 봄), 001, 003 (회사 판정) |
| 차이 | +42.9%p [+31.4, +55.7] | +44.3%p [+31.4, +57.1] | |

- OpenDART 조회를 쓰고도 틀린 11건의 원인: 채점 규칙 5 (001, 003, 026, 032, 046), 다른 계정을 조회 4 (027, 035, 043, 061), 별도를 물었는데 연결을 조회 1 (047), 두 값 중 하나만 말함 1 (019).
- 양쪽에 같은 기준(답 문장에 정답이 최종 답으로 적혀 있으면 정답)을 적용했다. AI 보조 1차 판정이며 팀 검수 중이다(`docs/deliverables/review_h3_h5.xlsx`). **보고 값은 8과 38을 유지한다.**

### 보고서에 넣을 문장 초안
> 유형별로 보면 기업 비교가 가장 어려웠다. RAG는 기업 비교 25문항을 하나도 맞히지 못했고, RAG + OpenDART는 11문항을 맞혔다(+44.0%p [+28.0, +64.0]). "어느 회사가 더 큰가"를 값과 함께 답해야 하는 12문항에서는 1문항만 정답이었다. 이 중 8문항은 질문에 "얼마" 같은 표현이 없어 조회 규칙이 숫자 질문으로 보지 않았고, 조회 없이 RAG로 넘어가 틀렸다. 조회가 이루어진 3문항은 조회 값이 모두 맞았으므로, 남은 문제는 비교 계산이 아니라 조회를 시작하는 규칙이다.

## H6. 모델·설정표
""")
w(f"""**한 줄 결론:** 아래 값은 코드, 저장된 설정, 로그, 모델 가중치 파일에서 확인했다. 확인하지 못한 칸은 "미확인"이다.

### H6-1. 학습한 검색 모델
| 모델 | 용도 | 파라미터 수 | lr | batch | epoch (step) | 음성(negative) 구성 | max length | seed | GPU · 학습 시간 |
|---|---|---|---|---|---|---|---|---|---|
| KURE-v1 임베딩 (파인튜닝) | 질문·청크 임베딩 검색 | 567,754,752 | 1e-5 (warmup 10%) | 32 (mini-batch 8) | 1 (146) | 쌍마다 hard negative 1개: 질문에 연도가 있으면 같은 회사 다른 연도 {h6['hard_year']:,}개, 없으면 같은 회사 다른 섹션 {h6['hard_section']:,}개 + 같은 batch의 다른 청크 | 512 | 42 (반복 43, 44) | RTX 4090 1장 · 231초 |
| KLUE-RoBERTa 리랭커 (학습) | 상위 20개 리랭킹 | 110,618,881 | 2e-5 (warmup 10%) | 16 | 1 (1,006) | 쌍마다 2–3개: 다른 연도 {h6['reranker_negatives']['neg_year']:,} / 다른 섹션 {h6['reranker_negatives']['neg_section']:,} / 다른 학습 회사 {h6['reranker_negatives']['neg_easy']:,} (양성 4,646 포함 {h6['reranker_rows']:,}행) | 512 (질문 + 청크) | 42 (반복 43, 44) | RTX 4090 (서버 GPU 2번) · 81초 |
| bge 리랭커 (파인튜닝, bge-reranker-v2-m3) | 상위 20개 리랭킹 | 567,755,777 | 2e-5 (warmup 10%) | 16 | 1 (1,006) | KLUE와 같은 {h6['reranker_rows']:,}행 | 512 (질문 + 청크) | 42 (반복 43, 44) | RTX 4090 (서버 GPU 3번) · 260초 |
| bge 리랭커 (학습 없음, bge-reranker-v2-m3) | 비교 기준 | 567,755,777 | — | — | — | — | 512 (질문 + 청크) | — | — |

- 학습 쌍은 세 모델 모두 같은 4,646쌍(학습 회사 20개, 평가 10개사와 겹침 0)이다. 정밀도는 bf16, 손실은 임베딩 CachedMultipleNegativesRankingLoss, 리랭커 BinaryCrossEntropyLoss다.
- 검색 모델은 생성을 하지 않으므로 디코딩 설정이 없다. 리랭커 학습 기록(`reranker_meta_*.json`)에는 GPU 이름이 없다. 실행 로그(`pipeline.log`)의 GPU 번호(KLUE 2번, bge 3번)와 서버 구성(RTX 4090 4장, `docs/handoff.md` 환경 표)으로 적었다. 최대 메모리는 4.7 / 15.2 GB.

### H6-2. 생성·판정 LLM (학습하지 않음)
| 모델 | 용도 | 파라미터 수 | temperature | top_p | max tokens | seed | 최대 길이 · dtype | GPU · 걸린 시간 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 학습 쌍 생성 (청크 3,539개, 청크당 질문 2개) | 7,615,616,512 | 0.7 | 0.9 | 512 | 42 | 4,096 · bfloat16 | GPU 이름 미확인 · 487초 |
| EEVE-Korean-Instruct-10.8B-v1.0 | 자체 평가셋 초안 생성 (프롬프트 479개) | 10,804,924,416 | 0.6 | 0.9 | 400 | 42 | 4,096 · bfloat16 + FP8 | GPU 이름 미확인 · 44초 |
| EXAONE-3.5-7.8B-Instruct | 답변 (LLM 단독 / RAG / RAG + OpenDART) | 7,818,448,896 | 0.0 | 지정 안 함 (기본 1.0) | 512 | 42 (엔진) | 8,192 · bfloat16 | RTX 4090 1장 · 시간 미확인 |
| EXAONE-3.5-7.8B-Instruct | 학습 쌍 판정 (4,646쌍, 필터 실험용, 최종 모델에는 채택 안 함) | 위와 같음 | 0.0 | 지정 안 함 (기본 1.0) | 160 | 42 (엔진) | 4,096 · bfloat16 | GPU 이름 미확인 · 933초 (모델 로드 포함) |

- vLLM은 모두 0.31.0이다(설정 파일 또는 로그에서 확인). 파라미터 수는 저장된 가중치 파일의 텐서 크기를 더한 값이다.
- lr, batch, epoch, 음성 구성은 학습하지 않은 LLM에는 해당하지 않아 열을 뺐다.
- EXAONE 답변 행의 GPU는 12/15 반복 실행(H4)에서 확인했다.

### H6-3. 그림 (12/17, 보고서 가독성 가이드 6절)
`scripts/final_figures.py`로 `docs/final/fig_*.png`(300 dpi)와 `.pdf` 7개를 다시 만들었다. 폭은 정확히 16 cm 또는 8 cm, 글자는 모두 9 pt(NanumGothic, 빼기 기호 U+2212는 DejaVu Sans), 막대는 0부터, 모든 축에 이름과 단위가 있다. 용어는 "파인튜닝 KURE / 공개 KURE / 리랭커 / 리랭킹 없음 / bge 리랭커 (학습 없음) / bge 리랭커 (파인튜닝) / KLUE-RoBERTa 리랭커"로 맞췄다.
| 그림 | 폭 | 세로축 | 가로축 |
|---|---|---|---|
| fig_main_gain | 16 cm | 평가셋 · 검색 조건 | R@5 차이 (%p) |
| fig_reranker_split (새 그림) | 16 cm | 평가셋 | R@5 차이 (%p) |
| fig_other_company | 16 cm | 1위 청크가 다른 회사인 질문 비율 (%), 두 칸 모두 | 평가셋 (문항 수) |
| fig_subgroup | 8 cm | 질문 집단 (문항 수) | R@5 차이 (%p) |
| fig_numeric | 8 cm | 수치 정답률 (%) | 답변 방식 |
| fig_reranker | 8 cm | 리랭커 | R@5 (0–1) |
| fig_g3_filter | 8 cm | 학습 쌍 구성 | MRR@10 (0–1) |

## 슬라이드·results.md 숫자와 달라진 값
| # | 어디 | 지금 적힌 값 | 확인한 값 | 처리 제안 |
|---|---|---|---|---|
| 1 | results.md §13, 슬라이드 BM25 | 0.078 (공개 KURE 대비 −23.3%p) | 필터를 켜면 0.300, 공개 KURE + RRF + 필터와의 R@5 차이 확인하지 못함 | results.md 반영(12/15). 슬라이드는 팀 |
| 2 | results.md §0·§13 | 수치 정답률이 자체 test보다 낮은 이유 = 두 값·회사까지 맞혀야 해서 | 회사+값 12문항 중 8문항은 조회를 시작하지 않음, 2문항은 채점 규칙 | results.md 반영(12/15) |
| 3 | results.md §13 각주 | 사람이 보면 38 → 40/70 | 답 문장을 읽어 판정하면 38 → 43/70. 같은 기준이면 RAG도 8 → 12/70 (팀 확인 필요) | 양쪽을 함께 적는다. 보고 값은 38과 8 유지 |
| 4 | 주 결과 38/70 | 고정 값처럼 적음 | 수정 전 코드는 동점 처리에 따라 38 또는 39. 12/15 코드 수정 후 1회 재실행 39/70 | 헤드라인 38 유지, 사후 결과로 적음(results.md §13 각주 반영) |
| 5 | results.md §13 검색과 읽기 7/50 | "정답 청크가 있는데 못 읽음" | 정답 청크가 하나라도 있으면 포함으로 셈. 표본 20건 중 4건은 한 회사 숫자가 문맥에 없었음 | "읽기 문제"의 정의를 각주로 적는다 |
| 6 | `configs/kure_m_hard.yaml`, 학습 기록 | 다른 섹션 음성 2,568개 | {h6['hard_section']:,}개. 2,568에는 연도 음성과 본문이 같은 {h6['year_neg_and_section_neg_same_text']}개가 중복 | 설정 파일 고침(12/15, 학습에는 영향 없음) |
| 7 | 그림 fig_reranker | 축 0–100(%), 막대 글자는 0.455 | 축을 0–1로 바꿔 글자와 맞춤. 값은 같음 | 슬라이드 그림도 바꿀지 팀이 정한다 |
""")
(ROOT / "docs/final/report_addenda.md").write_text("\n".join(L), encoding="utf-8")
js = {"note": "post-hoc analyses, 2026-12-15 (updated 12/17); paired bootstrap 1,000, seed 42; headline numbers unchanged",
      "H1": h1 | {"explanation": hx}, "H2": h2, "H3": h3, "H4": h4 | {"after_fix_12_15": hf, "hash_seed_check_20": {"human-061": {"wrong_account": 15, "correct_account": 5}, "human-035": {"wrong_account": 10, "no_lookup": 10}}},
      "H5": h5 | {"grading_check": gc, "read_by_ai_first_pass": {"RAG": 12, "RAG + OpenDART": 43, "diff": 31 / 70, "ci95": [0.314, 0.571]}}, "H6": h6}
(ROOT / "docs/final/report_addenda.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n".join(L))
