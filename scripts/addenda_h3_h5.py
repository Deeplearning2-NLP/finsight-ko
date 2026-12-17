"""Report addenda H3 (reading errors of RAG), H5 (by question type), H6 counts. Post-hoc (12/15), stored outputs only.
H3: items whose gold chunk is in the RAG top-5 but the RAG answer is wrong (43); 20 sampled with seed 42 and read by hand
    (Claude read the question, the team answer, the RAG output and the context text given to the LLM; labels below).
H5: retrieval R@5 and numeric accuracy per question type with paired bootstrap 1,000 (seed 42, items).
-> outputs/midterm/addenda/h3.json, h5.json, h6_counts.json
Usage: .venv/bin/python scripts/addenda_h3_h5.py"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import human_test_numeric_key as h  # noqa: E402
from eval_corpus_a_diagnostics import cluster_bootstrap, hits  # noqa: E402

M = ROOT / "outputs/midterm"
A = M / "addenda"
MAIN = "RAG + OpenDART (12/2 개선, 주 결과)"
TYPES = {1: "단일 수치", 2: "연도 비교", 3: "기업 비교", 4: "서술", 5: "답 없음"}
LAB = {1: "① 행", 2: "② 열", 3: "③ 연결/별도", 4: "④ 단위", 5: "⑤ 계산", 6: "⑥ 답 거부", 7: "⑦ 기타"}
# qid suffix -> (label, all needed figures in the text given to the LLM?, one-line evidence)
READ = {
    "001": (6, True, "두 회사 매출액 행(300,870,903 / 87,728,182백만원)이 모두 있는데 정보가 없다고 답함"),
    "002": (6, True, "영업이익 행(9,819,769 / 7,233,120)이 모두 있는데 구분되어 있지 않다고 답함"),
    "003": (6, False, "삼성전자 자산총계만 있고 SK하이닉스 자산총계는 문맥에 없음"),
    "008": (6, True, "국민은행 530,012,853, 현대자동차 282,463,355(2024 보고서 전기 열)가 있는데 비교 불가라고 답함"),
    "009": (6, True, "SK텔레콤 1,387,095백만원, 두나무 983,762,224,616원이 모두 있는데 비교 정보 부족이라고 답함"),
    "010": (6, True, "현금및현금성자산 행이 두 회사 모두 있는데 없다고 답함"),
    "011": (6, False, "삼성전자 24,929,171만 있고 LG전자 연구개발비 총액은 문맥에 없음"),
    "019": (6, True, "부채총계 524,859,860 / 205,444,962가 모두 있는데 명시되지 않았다고 답함"),
    "022": (6, True, "삼성전자 1,444원, LG전자 800원(2024 보고서 전기 열)이 있는데 불가하다고 답함. 삼성전자의 1,446원을 LG전자 값으로 읽음"),
    "023": (6, False, "삼성전자 매출원가만 있고 SK하이닉스 매출원가는 문맥에 없음"),
    "024": (6, False, "현대자동차 합계 72,689명은 있으나 기아 청크는 표 머리글만 있어 35,847명이 문맥에 없음"),
    "028": (4, True, "행·열·뺄셈 방향은 맞음. key_value를 백만원 단위 그대로 26,159,985로 적음(뺄셈도 1,000백만원 어긋남)"),
    "044": (2, True, "2023년 말 385,404,070 대신 2022년 말 374,671,976을 두 해 모두에 적음"),
    "051": (4, True, "35,021,531백만원을 35조 2,150억원으로 잘못 환산(정답 35조 215억원)"),
    "054": (2, True, "2022년 3,500원 대신 2023년 보고서 당기 열의 5,600원을 고름"),
    "057": (3, True, "요약 별도재무정보의 자산총계 500,343,475를 고름. 연결은 517,769,512"),
    "059": (1, True, "재고자산 행(8,875,615) 대신 유동자산 행(29,536,215)을 고름. 원 환산도 10배 틀림"),
    "067": (5, True, "금융원가 7,535,228을 찾고도 기타금융비용을 더하고 금융수익을 빼는 불필요한 계산을 함"),
    "068": (4, True, "기본주당이익 1,667원을 1,667,000원으로 1,000배 환산함"),
    "069": (6, True, "자본총계 행(3,968,960,687,722원)이 있는데 확인할 수 없다고 답함"),
}
CMP12 = {  # 회사+값 12 items, main condition: (cause, one line)
    "001": ("조회 맞음 / 판정 규칙", "조회 차이 213조 1,427억 2,100만원 맞음. 답이 \"삼성전자, 차이: …\"로 비교어가 없어 자동 판정이 회사를 못 읽음"),
    "003": ("조회 맞음 / 판정 규칙", "조회 차이와 답 문장 모두 맞음. \"SK하이닉스의 100조 …보다\"를 자동 판정이 잘못 읽음"),
    "004": ("조회 안 함 (규칙)", "RAG로 넘어가 기아 순이익 8,777,817을 현대차 값으로 적고 단위도 틀림"),
    "005": ("조회 안 함 (규칙)", "RAG로 넘어가 답 거부"),
    "007": ("조회 안 함 (규칙)", "RAG로 넘어가 답 거부. 정답 청크도 top-5에 없음"),
    "009": ("조회 안 함 (규칙)", "RAG로 넘어가 답 거부"),
    "011": ("조회 값 없음 (API 밖)", "연구개발비용 총액은 OpenDART에 없음. RAG로 넘어가 답 거부"),
    "013": ("조회 안 함 (규칙)", "RAG로 넘어가 답 거부"),
    "016": ("조회 안 함 (규칙)", "RAG로 넘어가 틀린 값으로 두나무가 더 크다고 답함. 정답 청크도 top-5에 없음"),
    "018": ("정답", "조회 차이 20조 588억 2,200만원과 회사 모두 맞음"),
    "020": ("조회 안 함 (규칙)", "RAG로 넘어가 답 거부. 정답 청크도 top-5에 없음(별도 매출 질문)"),
    "022": ("조회 안 함 (규칙)", "RAG로 넘어가 답 거부"),
}


def pb(d):
    return {"diff": float(d.mean()), "ci95": cluster_bootstrap(d, np.arange(len(d)), 1000)["ci95"]}


def main():
    key = h.load_key()
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    raw = {r["qid"]: r for r in map(json.loads, open(M / "human_test/numeric_raw.jsonl", encoding="utf-8"))}
    per = json.loads((M / "human_test/numeric_key.json").read_text())["items"]
    # H3
    wrong = sorted(q for q, p in per.items() if p["gold_in_top5"] and not p["score"]["RAG"])
    smp = sorted(random.Random(42).sample(wrong, 20))
    assert len(wrong) == 43 and [q[-3:] for q in smp] == sorted(READ)
    rows = [{"qid": q, "type": TYPES[its[q]["type"]], "question": its[q]["question"], "answer": its[q]["answer_text"],
             "rag_answer": h.answer_text(raw[q]["s1"]), "rag_key": h.finals(raw[q])["RAG"][0], "label": LAB[READ[q[-3:]][0]],
             "figures_in_context": READ[q[-3:]][1], "evidence": READ[q[-3:]][2], "opendart_correct": per[q]["score"][MAIN]} for q in smp]
    cnt = {l: sum(r["label"] == l for r in rows) for l in LAB.values()}
    ref = [r for r in rows if r["label"] == LAB[6]]
    h3 = {"pool": 43, "n": 20, "seed": 42, "counts": cnt, "refusal_with_figures": sum(r["figures_in_context"] for r in ref),
          "refusal_without_figures": sum(not r["figures_in_context"] for r in ref),
          "refusal_by_type": {t: sum(r["type"] == t for r in ref) for t in TYPES.values()},
          "opendart_correct": sum(r["opendart_correct"] for r in rows),
          "pool43_refused": sum(h.finals(raw[q])["RAG"][0] is None for q in wrong),
          "pool43_opendart_correct": sum(per[q]["score"][MAIN] for q in wrong), "rows": rows}
    (A / "h3.json").write_text(json.dumps(h3, ensure_ascii=False, indent=1))
    # H5
    S = json.loads((M / "human_test/rankings.json").read_text())
    gold = [set(its[q]["gold_chunk_ids"]) for q in S["qids"]]
    ty = np.array([its[q]["type"] for q in S["qids"]])
    ret = {"공개 KURE + 필터 (RRF)": "공개 KURE + RRF + 필터", "파인튜닝 KURE + 필터 (RRF)": "미세조정 KURE + RRF + 필터",
           "+ KLUE 리랭커": "+ KLUE-RoBERTa 재정렬기"}
    H = {k: hits(S["rankings"][v], gold, 5) for k, v in ret.items()}
    num = {"LLM 단독": "LLM 단독", "RAG": "RAG", "RAG + OpenDART": MAIN}
    qn = sorted(per)
    tn = np.array([per[q]["type"] for q in qn])
    N = {k: np.array([per[q]["score"][v] for q in qn]) for k, v in num.items()}
    una = [r for q, r in raw.items() if its[q]["type"] == 5]
    h5 = {"retrieval": {}, "numeric": {}}
    for t, lab in list(TYPES.items())[:4] + [(0, "전체")]:
        m = ty == t if t else np.ones(len(ty), bool)
        k = list(H)
        h5["retrieval"][lab] = {"n": int(m.sum()), **{s: int(v[m].sum()) for s, v in H.items()},
                                "파인튜닝 - 공개": pb(H[k[1]][m].astype(float) - H[k[0]][m]), "KLUE - 파인튜닝": pb(H[k[2]][m].astype(float) - H[k[1]][m])}
    for t, lab in list(TYPES.items())[:3] + [(0, "전체")]:
        m = tn == t if t else np.ones(len(tn), bool)
        h5["numeric"][lab] = {"n": int(m.sum()), **{s: int(v[m].sum()) for s, v in N.items()},
                              "lookup_used": sum(per[q]["tool_used"] for q, u in zip(qn, m) if u),
                              "correct_when_lookup_used": sum(per[q]["tool_used"] and per[q]["score"][MAIN] for q, u in zip(qn, m) if u),
                              "RAG+OpenDART - RAG": pb(N["RAG + OpenDART"][m].astype(float) - N["RAG"][m])}
    h5["unanswerable"] = {"n": len(una), **{c: sum(h.finals(r)[v][0] is None for r in una) for c, v in num.items()}}
    assert {"human-" + k for k in CMP12} == {q for q, k in key.items() if k["mode"] == "회사+값"}
    assert all((CMP12[q[-3:]][0] == "정답") == per[q]["score"][MAIN] for q, k in key.items() if k["mode"] == "회사+값")
    nolook = [q for q in qn if raw[q]["tool"]["key"] is None]
    why = {}
    for q in nolook:
        tr = raw[q]["tool"]["trace"]
        w = (tr.get("rule") or {}).get("why") or tr.get("status")
        why.setdefault(w, []).append(q)
    for q, (c, _) in (("human-" + k, v) for k, v in CMP12.items()):
        assert (c == "조회 안 함 (규칙)") == (q in why.get("no numeric intent", [])), q
    h5["no_lookup_reason_70"] = why
    h5["company_value_12"] = [{"qid": "human-" + k, "question": its["human-" + k]["question"], "cause": a, "note": b} for k, (a, b) in CMP12.items()]
    (A / "h5.json").write_text(json.dumps(h5, ensure_ascii=False, indent=1))
    # H6: hard negative composition
    p = pd.read_json(ROOT / "data/train/pairs_m1.jsonl", lines=True)
    y = p.neg_year.notna()
    ex = p.spec.map(lambda s: s["year"] == "explicit")
    h6 = {"pairs": len(p), "hard_year": int(y.sum()), "hard_section": int((~y).sum()), "year_neg_given_explicit_year": int((y & ex).sum()),
          "explicit_year_pairs": int(ex.sum()), "year_neg_and_section_neg_same_text": int((p.neg_year == p.neg_section).sum()),
          "reranker_rows": int(len(p) + p[["neg_year", "neg_section", "neg_easy"]].notna().sum().sum()),
          "reranker_negatives": {c: int(p[c].notna().sum()) for c in ("neg_year", "neg_section", "neg_easy")}}
    (A / "h6_counts.json").write_text(json.dumps(h6, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in h3.items() if k != "rows"}, ensure_ascii=False))
    print([(r["qid"], r["opendart_correct"]) for r in rows if r["opendart_correct"]])
    print(json.dumps({k: v for k, v in h5.items() if k != "company_value_12"}, ensure_ascii=False, indent=0))
    print(h6)


if __name__ == "__main__":
    main()
