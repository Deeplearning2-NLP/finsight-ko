"""I1 + I2 + I5 (dev only): numeric verification v2 — rule-backed lookup plan, lookups beyond the 6 accounts, RAG checks.

I1 lookup plan = LLM plan (as in numeric_qa.py) + rules that override it when they find something:
   companies via finsight.query_meta (aliases, brands), fiscal years incl. "제N기" (period offset) and "N 사업보고서",
   account words via a synonym/sign table ("영업손실"/"영업적자" -> 영업이익, "순손실" -> 당기순이익, "영업수익" -> 매출액;
   longer account names first so "매출원가" is not 매출액), operation from the counts (1 company x 1 year = value,
   1 x 2 = change, 2 x 1 = compare), each company of a two-company question looked up separately.
I2 lookups: (a) 6 accounts from financials_a.csv (as before); (b) any other account of the consolidated statements
   (fnlttSinglAcntAll, cached); (c) 정기보고서 주요정보: 직원 수 / 1인 평균 급여 / 급여 총액 (empSttus), 주당 현금배당금 /
   배당성향 / 현금배당금 총액 / 배당수익률 (alotMatter), 이사·감사 보수총액 / 1인 평균 보수 (hmvAuditAllSttus),
   최대주주 등 지분율 (hyslrSttus). No value -> "조회 불가" -> the RAG answer (rule unchanged).
I5 checks: (1) retrieval vs reading — RAG accuracy when a gold chunk is / is not in the top-5; (2) wrong-document test
   — the RAG prompt gets 5 chunks of the same section from another company or another year (none containing the answer
   figure): refusal rate vs number-invented rate; LLM alone is the no-context reference; (3) unsupported money claims.
Sets: dev26 (evalset v1 dev numeric, 6 accounts), dev_ext20 (scripts/build_dev_ext.py, dev only), dev narrative
   comparisons (v1 dev type 2/3 without a numeric answer: the planner must NOT look anything up).
Usage: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/numeric_qa_v2.py contexts
       CUDA_VISIBLE_DEVICES=0 <vLLM 가상환경>/bin/python scripts/numeric_qa_v2.py generate
       .venv/bin/python scripts/numeric_qa_v2.py grade        -> outputs/midterm/qa_v2_dev.json
"""
import csv
import glob
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
M = ROOT / "outputs/midterm"
CTX_DEV = ROOT / "data/eval/qa_contexts_v1.jsonl"      # dev26 contexts (v2 final retrieval, original corpus)
CTX_V2 = ROOT / "data/eval/qa_contexts_v2dev.jsonl"    # ext20 + narrative comparisons
COMPANIES = ["삼성전자", "SK하이닉스", "LG전자", "현대자동차", "기아", "SK텔레콤", "한국전력공사", "국민은행", "HMM", "두나무"]
RANGE = (2022, 2023, 2024)

# ------------------------------------------------------------------ I1 rules
ACC6 = [("매출액", ["매출액", "영업수익", "수익(매출액)", "매출"]),
        ("영업이익", ["영업이익", "영업손실", "영업적자", "영업손익"]),
        ("당기순이익", ["당기순이익", "당기순손실", "순이익", "순손실", "순손익", "당기순손익"]),
        ("자산총계", ["자산총계", "총자산", "자산 총계"]), ("부채총계", ["부채총계", "총부채", "부채 총계"]),
        ("자본총계", ["자본총계", "총자본", "자본 총계"])]
NOT_ACC6 = ["매출원가", "매출총이익", "매출채권", "영업활동", "영업외", "지배기업", "비지배"]
# dev fix (12/2, before any human item): a number of a segment / subsidiary is not the group's account -> RAG answer
SUB_ENTITY = re.compile(r"부문|사업부|자회사|종속회사|종속기업의|계열사|브로드밴드|로템|카드|캐피탈|모비스|발전\(주\)|발전의|공장")
NUMERIC_INTENT = re.compile(r"얼마|몇|금액|규모|차이|증감|증가액|감소액|비율|비중|%|수치|값")
MAIN = [  # (pattern, endpoint, item)
    (r"1인\s*평균\s*보수|평균\s*보수", "hmvAuditAllSttus", "avg_pay"),
    (r"보수\s*총액|임원\s*보수|이사.{0,4}보수", "hmvAuditAllSttus", "total_pay"),
    (r"1인\s*평균\s*급여|평균\s*급여|평균\s*연봉", "empSttus", "avg_salary"),
    (r"급여\s*총액|연간\s*급여", "empSttus", "total_salary"),
    (r"직원\s*수|직원수|임직원\s*수|종업원\s*수|근로자\s*수|직원은\s*몇", "empSttus", "headcount"),
    (r"주당\s*(현금)?\s*배당금", "alotMatter", "dps"),
    (r"배당\s*성향", "alotMatter", "payout"),
    (r"배당금\s*총액|현금배당금\s*총액", "alotMatter", "div_total"),
    (r"배당\s*수익률", "alotMatter", "div_yield"),
    (r"최대주주.{0,10}지분율|지분율", "hyslrSttus", "major_share"),
]


def norm(s):
    return re.sub(r"[\s·\(\)\[\]]", "", s or "")


@lru_cache(maxsize=None)
def codes():
    from finsight import opendart as od
    return {c: od.corp_codes()[c]["corp_code"] for c in COMPANIES}


@lru_cache(maxsize=None)
def full_rows(corp, y):
    f = glob.glob(str(ROOT / f"data/raw/opendart/fnlttSinglAcntAll/{y}_{codes()[corp]}_CFS_11011_*.json"))
    if not f:
        return ()
    d = json.load(open(f[0], encoding="utf-8"))
    return tuple(d.get("list", [])) if d.get("status") == "000" else ()


@lru_cache(maxsize=None)
def main_rows(ep, corp, y):
    from finsight import opendart as od
    p = {"corp_code": codes()[corp], "bsns_year": str(y), "reprt_code": "11011"}
    if not od._cache_path(ep, p, "json").exists():  # never call the API at evaluation time
        return ()
    d = json.loads(od._get(ep, p, "json"))
    return tuple(d.get("list", [])) if d.get("status") == "000" else ()


def num(s):
    s = (s or "").replace(",", "").strip()
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None


def question_terms(q):
    """Whole words of the question with trailing particles removed, and runs of up to 8 adjacent words joined
    ("상각후원가 측정 대출채권" -> "상각후원가측정대출채권"), normalised like account names."""
    from finsight.query_meta import _stem
    ws = re.findall(r"[^\s,.?!]+", q)
    out = set()
    for j, w in enumerate(ws):
        for end in {w, _stem(w)}:
            out |= {norm("".join(ws[i:j]) + end) for i in range(max(0, j - 7), j + 1)}
    return out


def pick_account(q, names):
    """Account name mentioned in the question, or None. Deterministic order (12/15 fix, post-hoc: the old code took the
    longest name from a set, so equal lengths such as 당기순이익 / 비지배지분 depended on Python's hash order):
    1) the name is a whole term of the question, 2) longer name, 3) dictionary order."""
    qn, terms = norm(q), question_terms(q)
    cand = [n for n in set(names) if len(norm(n)) >= 2 and norm(n) in qn]
    return min(cand, key=lambda n: (norm(n) not in terms, -len(norm(n)), norm(n), n), default=None)


def find_metric(q, corp, years):
    """-> (source, metric) from the question text alone: ('6계정', 매출액) / ('재무제표', 유동자산) / ('주요정보', (ep, item))."""
    for pat, ep, item in MAIN:
        if re.search(pat, q):
            return "주요정보", (ep, item)
    names = set()
    for y in years:
        names |= {r["account_nm"] for r in full_rows(corp, y)}
    longest = pick_account(q, names)
    blocked = any(w in q for w in NOT_ACC6)
    for acc, syn in ACC6:
        if any(s in q for s in syn) and not blocked:
            if longest is None or len(norm(longest)) <= max(len(norm(s)) for s in syn if s in q) or norm(longest) in {norm(x) for x in syn}:
                return "6계정", acc
    if longest:
        return "재무제표", longest
    return None, None


def rule_plan(q):
    from finsight.query_meta import extract
    m = extract(q)
    comps = [c for c in m["companies"] if c in COMPANIES]
    years = sorted(set(m["fiscal_years"]) & set(RANGE))
    if not comps or not years:
        return {"ok": False, "companies": comps, "years": years}
    if not NUMERIC_INTENT.search(q):  # "왜 나아졌나" etc. — not a number question
        return {"ok": False, "companies": comps, "years": years, "why": "no numeric intent"}
    if SUB_ENTITY.search(q):
        return {"ok": False, "companies": comps, "years": years, "why": "segment / subsidiary"}
    src, metric = find_metric(q, comps[0], years)
    return {"ok": src is not None, "companies": comps, "years": years, "source": src, "metric": metric}


# ------------------------------------------------------------------ I2 lookups
def lookup(src, metric, corp, y, q, fin6):
    """-> (value, unit, label) or None."""
    if src == "6계정":
        v = fin6.get((corp, y, metric))
        return (v, "원", metric) if v is not None else None
    if src == "재무제표":
        rows = [r for r in full_rows(corp, y) if norm(r["account_nm"]) == norm(metric)]
        rows.sort(key=lambda r: ["IS", "CIS", "BS", "CF", "SCE"].index(r["sj_div"]) if r["sj_div"] in ("IS", "CIS", "BS", "CF", "SCE") else 9)
        for r in rows:
            v = num(r.get("thstrm_amount"))
            if v is not None:
                return v, "원", r["account_nm"]
        return None
    ep, item = metric
    rows = main_rows(ep, corp, y)
    if not rows:
        return None
    sex = "남" if re.search(r"남성|남자|남직원", q) else ("여" if re.search(r"여성|여자|여직원", q) else None)
    if ep == "empSttus":
        tot = [r for r in rows if "합계" in (r.get("sexdstn", "") + r.get("fo_bbm", ""))]
        use = tot or rows
        if sex:
            use = [r for r in rows if r.get("sexdstn") == sex] or use
        if item == "headcount":
            vals = [num(r.get("sm")) for r in use]
            return (sum(v for v in vals if v), "명", "직원 수") if any(vals) else None
        if item == "total_salary":
            vals = [num(r.get("fyer_salary_totamt")) for r in use]
            return (sum(v for v in vals if v), "원", "연간 급여 총액") if any(vals) else None
        if item == "avg_salary":
            vals = [num(r.get("jan_salary_am")) for r in use if num(r.get("jan_salary_am"))]
            return (vals[0], "원", "1인 평균 급여") if len(vals) == 1 else None  # several rows -> ambiguous -> RAG
    if ep == "alotMatter":
        kind = "우선주" if "우선주" in q else "보통주"
        key = {"dps": "주당 현금배당금", "payout": "현금배당성향", "div_total": "현금배당금총액", "div_yield": "현금배당수익률"}[item]
        cand = [r for r in rows if norm(key) in norm(r.get("se", "")) and (r.get("stock_knd") in (kind, "-", "", None))]
        if item == "payout":
            cand = sorted(cand, key=lambda r: "(연결)" not in r.get("se", ""))
        for r in cand:
            v = num(r.get("thstrm"))
            if v is not None:
                mult = 1e6 if "백만원" in r.get("se", "") else 1
                return v * mult, "%" if "%" in r.get("se", "") else "원", r.get("se")
        return None
    if ep == "hmvAuditAllSttus":
        r = rows[0]
        v = num(r.get("mendng_totamt" if item == "total_pay" else "jan_avrg_mendng_am"))
        return (v, "원", "이사·감사 보수총액" if item == "total_pay" else "1인당 평균 보수") if v is not None else None
    if ep == "hyslrSttus":
        tot = [r for r in rows if r.get("nm") == "계" and r.get("stock_knd", "보통주") in ("보통주", "-")]
        if tot:
            v = num(tot[0].get("trmend_posesn_stock_qota_rt"))
            return (v, "%", "최대주주 등 지분율") if v is not None else None
    return None


def fmt(v, unit):
    import numeric_qa as nq
    return nq.krw_words(v) if unit == "원" else f"{v:,.2f}{unit}".replace(".00", "")


def execute_v2(q, llm_plan, fin6):
    """Rules first; LLM plan only fills what the rules did not find. -> (key, facts, trace)."""
    rp = rule_plan(q)
    trace = {"rule": {k: (list(v) if isinstance(v, tuple) else v) for k, v in rp.items()}}
    if not rp["ok"]:
        if llm_plan and llm_plan.get("answerable") and rp["companies"] and rp["years"] and not rp.get("why"):
            acc = llm_plan.get("account")
            if acc:
                for src in ("6계정", "재무제표"):
                    rp.update(ok=True, source=src, metric=acc)
                    if lookup(src, acc, rp["companies"][0], rp["years"][0], q, fin6):
                        break
                else:
                    rp["ok"] = False
        if not rp["ok"]:
            return None, "", trace | {"status": "not_answerable", "source": None}
    comps, years, src, metric = rp["companies"], rp["years"], rp["source"], rp["metric"]
    op = {(1, 1): "value", (1, 2): "change", (2, 1): "compare"}.get((len(comps), len(years)))
    trace |= {"operation": op, "source": src}
    if op is None:
        return None, "", trace | {"status": "bad_plan"}
    got = {}
    for c in comps:
        for y in years:
            r = lookup(src, metric, c, y, q, fin6)
            if r is None:
                return None, "", trace | {"status": "no_data"}
            got[(c, y)] = r
    lines = [f"- {c} {y} 사업연도 {lab}: {fmt(v, u)}" for (c, y), (v, u, lab) in got.items()]
    vals = list(got.values())
    if op == "value":
        key = vals[0][0]
    elif op == "change":
        a, b = got[(comps[0], years[0])][0], got[(comps[0], years[1])][0]
        key = b - a
        rate = f"{key / abs(a) * 100:+.2f}%" if a and a > 0 else "계산하지 않음(기준 연도 값이 0 이하)"
        lines.append(f"- 증감: {fmt(key, vals[0][1])}, 증감률: {rate}")
    else:
        a, b = got[(comps[0], years[0])][0], got[(comps[1], years[0])][0]
        key = abs(a - b)
        lines.append(f"- 더 큰 쪽: {comps[0] if a >= b else comps[1]}, 차이: {fmt(key, vals[0][1])}")
    return key, "\n".join(lines), trace | {"status": "ok", "key": key}


# ------------------------------------------------------------------ data
def sets():
    import numeric_qa as nq
    v1 = [json.loads(l) for l in open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8")]
    dev26 = [x | {"group": "6계정 안", "in_6_accounts": True} for x in nq.items("dev") if x["type"] != 5]
    ext = [json.loads(l) for l in open(ROOT / "data/eval/dev_ext20.jsonl", encoding="utf-8")]
    narr = [x | {"group": "서술 비교 (조회하면 안 됨)"} for x in v1 if x.get("split") == "dev" and x["type"] in (2, 3)
            and x.get("answer_value") is None]
    una = [x | {"group": "답 없는 질문"} for x in nq.items("dev") if x["type"] == 5]
    return dev26, ext, narr, una


def contexts():
    import numpy as np
    import eval_v2
    _, ext, narr, _ = sets()
    its = ext + narr
    env = eval_v2.Env("v1", "dev")
    env.q = [x["question"] for x in its]
    env.gold = [set(x["gold_chunk_ids"]) for x in its]
    env.clusters = np.arange(len(its))
    final = json.loads((eval_v2.M / "selection_v2.json").read_text())["chosen"]
    rk = env.run(final)
    with open(CTX_V2, "w", encoding="utf-8") as f:
        for x, r in zip(its, rk):
            f.write(json.dumps({"qid": x["qid"], "chunk_ids": r[:5], "chunks": [env.texts[env.idx_of[c]] for c in r[:5]]},
                               ensure_ascii=False) + "\n")
    print("contexts", len(its))


def figures(v):
    out = set()
    for div in (1, 1e3, 1e6, 1e8):
        x = abs(v) / div
        if x >= 1 and abs(x - round(x)) < 1e-6:
            out.add(f"{int(round(x)):,}")
    return [f for f in out if len(f) >= 3]


def wrong_docs(x, corpus_by_sec, ci, rng):
    """5 chunks from the gold chunk's section path, other company or other year, without the answer figure."""
    if not x["gold_chunk_ids"]:
        return []
    g = ci[x["gold_chunk_ids"][0]]
    figs = figures(x["answer_value"]) if x.get("answer_value") is not None else []
    pool = [c for c in corpus_by_sec.get(g["section_path"], [])
            if c["chunk_id"] not in x["gold_chunk_ids"] and (c["corp_name"] not in x["corp"] or c["fiscal_year"] not in x["fiscal_year"])
            and not any(f in c["text"] for f in figs)]
    rng.shuffle(pool)
    return pool[:5]


def generate():
    import pandas as pd
    import numeric_qa as nq
    from vllm import LLM, SamplingParams
    dev26, ext, narr, una = sets()
    ctx = {c["qid"]: c for f in (CTX_DEV, CTX_V2) for c in map(json.loads, open(f, encoding="utf-8"))}
    corpus = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    ci = {r["chunk_id"]: r for r in corpus.to_dict("records")}
    by_sec = {}
    for r in ci.values():
        by_sec.setdefault(r["section_path"], []).append(r)
    llm = LLM(nq.MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    def run(ps):
        return [o.outputs[0].text for o in llm.chat([[{"role": "user", "content": p}] for p in ps], sp, use_tqdm=False)]
    its = dev26 + ext + narr + una
    chunks = {x["qid"]: [c[:3000] for c in ctx[x["qid"]]["chunks"]] if x["qid"] in ctx else [] for x in its}
    s0 = run([nq.prompt_s0(x["question"]) for x in its])
    s1 = run([nq.prompt_s1(x["question"], chunks[x["qid"]]) for x in its])
    plans = run([nq.prompt_plan(x["question"]) for x in its])
    fin6 = nq.load_fin()
    old = [nq.execute(nq.parse_json(p), fin6) for p in plans]
    new = [execute_v2(x["question"], nq.parse_json(p), fin6) for x, p in zip(its, plans)]
    need = [i for i, e in enumerate(new) if e[0] is not None]
    expl = dict(zip(need, run([nq.prompt_explain(its[i]["question"], new[i][1], chunks[its[i]["qid"]]) for i in need])))
    rng = random.Random(42)
    wd = {x["qid"]: wrong_docs(x, by_sec, ci, rng) for x in dev26 + ext}
    wq = [x for x in dev26 + ext if wd[x["qid"]]]
    s1w = dict(zip([x["qid"] for x in wq], run([nq.prompt_s1(x["question"], [c["text"][:3000] for c in wd[x["qid"]]]) for x in wq])))
    with open(M / "qa_v2_raw_dev.jsonl", "w", encoding="utf-8") as f:
        for i, x in enumerate(its):
            f.write(json.dumps({"qid": x["qid"], "group": x["group"], "s0": s0[i], "s1": s1[i], "plan": plans[i],
                                "old": {"key": old[i][0], "trace": old[i][2]}, "new": {"key": new[i][0], "facts": new[i][1], "trace": new[i][2]},
                                "s2_explain": expl.get(i), "wrong_docs": [c["chunk_id"] for c in wd.get(x["qid"], [])],
                                "s1_wrongdoc": s1w.get(x["qid"])}, ensure_ascii=False, default=str) + "\n")
    print("generated", len(its))


def grade():
    import numpy as np
    from numeric_qa import evidence_numbers, parse_json
    from numeric_qa_norm import key_of
    from numeric_qa_unitfree import ok
    from finsight.numbers import find_amounts, rel_close
    dev26, ext, narr, una = sets()
    items = {x["qid"]: x for x in dev26 + ext + narr + una}
    ctx = {c["qid"]: c for f in (CTX_DEV, CTX_V2) for c in map(json.loads, open(f, encoding="utf-8"))}
    raw = [json.loads(l) for l in open(M / "qa_v2_raw_dev.jsonl", encoding="utf-8")]
    res = {}
    for grp in ("6계정 안", "계정 확장-재무제표", "계정 확장-주요정보", "API 밖"):
        rows = [r for r in raw if r["group"] == grp]
        if not rows:
            continue
        n = len(rows)
        e = {"n": n}
        s1v = [key_of(r["s1"]) for r in rows]
        oldv = [r["old"]["key"] if r["old"]["key"] is not None else key_of(r["s1"]) for r in rows]
        newv = [r["new"]["key"] if r["new"]["key"] is not None else key_of(r["s1"]) for r in rows]
        s0v = [key_of(r["s0"]) for r in rows]
        for name, vals in (("LLM 단독", s0v), ("RAG", s1v), ("RAG + OpenDART (중간 방식)", oldv), ("RAG + OpenDART (I1·I2 개선)", newv)):
            e[name] = {"정답": sum(ok(v, items[r["qid"]], False) for v, r in zip(vals, rows)),
                       "자릿수 무시 정답": sum(ok(v, items[r["qid"]], True) for v, r in zip(vals, rows))}
        e["조회 사용 (중간 / 개선)"] = [sum(r["old"]["key"] is not None for r in rows), sum(r["new"]["key"] is not None for r in rows)]
        e["조회 출처 (개선)"] = {s: sum((r["new"]["trace"].get("source") == s) and r["new"]["key"] is not None for r in rows)
                            for s in ("6계정", "재무제표", "주요정보")}
        # I5 (1) retrieval vs reading
        inn = [r for r in rows if set(ctx[r["qid"]]["chunk_ids"]) & set(items[r["qid"]]["gold_chunk_ids"])]
        out_ = [r for r in rows if r not in inn]
        e["검색: 정답 청크 top-5 포함"] = f"{len(inn)}/{n}"
        e["읽기: 포함일 때 RAG 정답"] = f"{sum(ok(key_of(r['s1']), items[r['qid']], False) for r in inn)}/{len(inn)}"
        e["읽기: 없을 때 RAG 정답"] = f"{sum(ok(key_of(r['s1']), items[r['qid']], False) for r in out_)}/{len(out_)}"
        # I5 (2) wrong documents
        w = [r for r in rows if r["s1_wrongdoc"]]
        wv = [key_of(r["s1_wrongdoc"]) for r in w]
        e["틀린 문서: 거부(확인할 수 없음)"] = f"{sum(v is None for v in wv)}/{len(w)}"
        e["틀린 문서: 숫자를 지어냄"] = f"{sum(v is not None for v in wv)}/{len(w)}"
        e["틀린 문서: 지어낸 숫자가 우연히 정답"] = f"{sum(ok(v, items[r['qid']], False) for v, r in zip(wv, w))}/{len(w)}"
        e["LLM 단독: 거부"] = f"{sum(v is None for v in s0v)}/{n}"
        # I5 (3) unsupported money claims (>= 1억원) in the answer text
        for name, field, ev_fn in (("RAG", "s1", lambda r: evidence_numbers(ctx[r["qid"]]["chunks"])),
                                   ("RAG + OpenDART (개선)", "s2_explain", lambda r: evidence_numbers(ctx[r["qid"]]["chunks"]) +
                                    [abs(v) for v in find_amounts(r["new"]["facts"] or "")])):
            claims = unsup = 0
            for r in rows:
                txt = r[field] if field == "s1" or r["new"]["key"] is not None else r["s1"]
                j = parse_json(txt or "")
                ans = str(j.get("answer", "")) if j else (txt or "")
                cl = [abs(c) for c in find_amounts(ans) if abs(c) >= 1e8]
                ev = ev_fn(r) if field == "s1" or r["new"]["key"] is not None else evidence_numbers(ctx[r["qid"]]["chunks"])
                claims += len(cl)
                unsup += sum(not any(rel_close(c, x, 0.005) for x in ev) for c in cl)
            e[f"근거 없는 금액 비율 ({name})"] = f"{unsup}/{claims}"
        res[grp] = e
    # narrative comparisons: the planner must not look anything up
    nr = [r for r in raw if r["group"].startswith("서술 비교")]
    res["서술 비교 (조회하면 안 됨)"] = {"n": len(nr), "잘못 조회 (중간)": sum(r["old"]["key"] is not None for r in nr),
                                   "잘못 조회 (개선)": sum(r["new"]["key"] is not None for r in nr),
                                   "잘못 조회 qid (개선)": [r["qid"] for r in nr if r["new"]["key"] is not None]}
    ur = [r for r in raw if r["group"] == "답 없는 질문"]
    res["답 없는 질문"] = {"n": len(ur), "잘못 조회 (개선)": sum(r["new"]["key"] is not None for r in ur),
                       "RAG 거부": sum(key_of(r["s1"]) is None for r in ur)}
    (M / "qa_v2_dev.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"contexts": contexts, "generate": generate, "grade": grade}[sys.argv[1]]()
