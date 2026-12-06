"""Human test numeric grading with the team answer key (12/7). The locked 12/6 run is not changed: this script only
reads its stored outputs (numeric_raw.jsonl, contexts.jsonl) and adds one generation stage that the 12/6 run should
have done (I5 wrong-document check on the 67 items whose answer_value was empty).

Key: docs/deliverables/human_test/numeric_answer_key.xlsx, sheet "채점 키" (team, from the answer text only; nobody
looked at system outputs). Columns used: 수치 묶음 (6계정 / 계정 확장 / 본문), 채점 방식, 채점 값 (; separated), 비교형 정답 회사.

Grading rule (fixed and committed BEFORE grading, docs/decisions.md 2026-12-07):
  final answer of a condition = (key value, answer text)
     LLM 단독 / RAG / 보조(단위 수정 근거): key_value and "answer" of that output
     RAG + OpenDART (12/2 개선, 주 결과): if the planner looked up a value -> tool key + answer of the explanation,
                                          else the RAG answer (same rule as the midterm)
     RAG + OpenDART (중간 방식, 참고): old tool key (no explanation text was generated) else the RAG answer
  단일    : key value within tolerance of the key (sign kept; company comparison also accepts -v, as before)
  모두    : every key value (absolute) is among {key value} + the amounts written in the answer text
  회사+값 : as 모두, and the larger company named in the answer is the key's company: first sentence with a comparative
            word (더/높/많/크/앞서/상회/우위) and a company before it; drop mentions followed by 보다/에 비해/대비; the
            mention closest to the comparative word must be the key company.
  tolerance: +-0.5% relative (as in all earlier numeric results); human-036 and human-051 (answers rounded to 억원)
            also accept |pred - key| <= 0.5억원.
Stages (lock files in outputs/midterm/human_test/.ran_<stage>, one run each):
  wrongdoc_gen (vLLM venv, GPU): I5 wrong documents for the 67 items                      -> wrongdoc_rest.jsonl
  grade        (project venv)  : accuracy by group, retrieval vs reading, wrong-doc refusal,
                                 unsupported amounts                                         -> numeric_key.json
Usage: CUDA_VISIBLE_DEVICES=1 /mnt/urp_jwl_shared/bk/vllm-venv/bin/python scripts/human_test_numeric_key.py wrongdoc_gen
       .venv/bin/python scripts/human_test_numeric_key.py grade"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs/midterm/human_test"
DATA = ROOT / "data/eval/human_test_v1.jsonl"
KEY = ROOT / "docs/deliverables/human_test/numeric_answer_key.xlsx"
EOK_TOL = {"human-036", "human-051"}
GROUPS = ("6계정", "계정 확장", "본문")
ALIAS = {"삼성전자": ["삼성전자"], "SK하이닉스": ["SK하이닉스", "하이닉스"], "LG전자": ["LG전자"],
         "현대자동차": ["현대자동차", "현대차"], "기아": ["기아"], "SK텔레콤": ["SK텔레콤", "SKT"],
         "한국전력공사": ["한국전력공사", "한국전력", "한전"], "국민은행": ["국민은행"], "HMM": ["HMM"], "두나무": ["두나무"]}
COMP = re.compile(r"더|높|많|크|앞서|상회|우위")
UNIT = {"천원": 1e3, "백만원": 1e6, "십억원": 1e9, "억원": 1e8, "조원": 1e12}


def lock(stage):
    f = OUT / f".ran_{stage}"
    if f.exists():
        sys.exit(f"{stage} already ran ({f.read_text().strip()})")
    f.write_text(f"key sha256 {hashlib.sha256(KEY.read_bytes()).hexdigest()}")


def load_key():
    """Parsed from the xlsx in the project venv; the vLLM venv (no openpyxl) reads the JSON copy written by `key`,
    checked against the xlsx sha256."""
    sha = hashlib.sha256(KEY.read_bytes()).hexdigest()
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        j = json.loads((OUT / "numeric_key_parsed.json").read_text())
        assert j["sha256"] == sha, "numeric_key_parsed.json is stale"
        return j["key"]
    import pandas as pd
    d = pd.read_excel(KEY, sheet_name="채점 키", dtype=str).fillna("")
    cols = {c.split("(")[0].strip(): c for c in d.columns}
    key = {}
    for r in d.to_dict("records"):
        vals = [float(v.replace(",", "")) for v in str(r[cols["채점 값"]]).split(";") if v.strip()]
        mode = r[cols["채점 방식"]].strip()
        assert mode in ("단일", "모두", "회사+값") and vals, r["qid"]
        assert mode != "회사+값" or r[cols["비교형 정답 회사"]].strip() in ALIAS, r["qid"]
        key[r["qid"]] = {"group": r[cols["수치 묶음"]].strip(), "mode": mode, "values": vals,
                         "company": r[cols["비교형 정답 회사"]].strip()}
    return key


def write_key():
    (OUT / "numeric_key_parsed.json").write_text(json.dumps({"sha256": hashlib.sha256(KEY.read_bytes()).hexdigest(), "key": load_key()},
                                                            ensure_ascii=False, indent=1))


def close(p, k, qid):
    return abs(p - k) <= 0.005 * abs(k) if k else p == 0


def close_any(p, k, qid):
    return close(p, k, qid) or (qid in EOK_TOL and abs(p - k) <= 0.5e8)


def text_numbers(text):
    from finsight.numbers import find_amounts
    out = [abs(v) for v in find_amounts(text)]
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(천원|백만원|십억원|억원|조원)", text):
        out.append(float(m.group(1).replace(",", "")) * UNIT[m.group(2)])
    for m in re.finditer(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?)(?![\d,.]*\s*년)", text):
        try:
            out.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return out


def larger_company(text):
    """First sentence with a comparative word: among the company mentions before that word, drop those followed by
    보다 / 에 비해 / 대비 and take the one closest to the comparative word."""
    for s in re.split(r"(?<=[.!?。])\s+|\n", text):
        m = COMP.search(s)
        if not m:
            continue
        hits = sorted((h.start(), h.end(), c) for c, names in ALIAS.items() for n in names for h in re.finditer(re.escape(n), s[:m.start()]))
        hits = [h for i, h in enumerate(hits) if not any(o[0] <= h[0] and h[1] <= o[1] and o != h for o in hits)]  # 한국전력공사 vs 한전
        if not hits:
            continue
        left = [c for st, en, c in hits if not re.match(r"\s*(?:의\s*\S+\s*)?(보다|에 비해|대비)", s[en:en + 12])]
        return left[-1] if left else None
    return None


def answer_text(out):
    import numeric_qa as nq
    j = nq.parse_json(out or "")
    return str(j.get("answer", "")) if j else (out or "")


def correct(key_val, text, k, qid, qtype):
    if k["mode"] == "단일":
        if key_val is None:
            return False
        cands = [key_val] + ([-key_val] if qtype == 3 else [])
        return any(close_any(c, k["values"][0], qid) for c in cands)
    pool = ([abs(key_val)] if key_val is not None else []) + text_numbers(text)
    vals_ok = all(any(close_any(p, abs(v), qid) for p in pool) for v in k["values"])
    if k["mode"] == "모두":
        return vals_ok
    return vals_ok and larger_company(text) == k["company"]


def finals(r):
    """condition -> (key value, answer text) of the final answer."""
    from numeric_qa_norm import key_of
    s1 = (key_of(r["s1"]), answer_text(r["s1"]))
    return {"LLM 단독": (key_of(r["s0"]), answer_text(r["s0"])), "RAG": s1,
            "RAG + OpenDART (12/2 개선, 주 결과)": (r["tool"]["key"], answer_text(r["s2_explain"])) if r["tool"]["key"] is not None else s1,
            "검색 RAG (단위 수정 근거, 보조)": (key_of(r["s1_unitfix"]), answer_text(r["s1_unitfix"])),
            "RAG + OpenDART (중간 방식, 참고)": (r["tool_old"]["key"], "") if r["tool_old"]["key"] is not None else s1}


def wrongdoc_gen():
    import random
    import pandas as pd
    import numeric_qa as nq
    import numeric_qa_v2 as v2
    from vllm import LLM, SamplingParams
    key = load_key()
    its = [x for x in map(json.loads, open(DATA, encoding="utf-8")) if x["type"] in (1, 2, 3)]
    raw = {r["qid"]: r for r in map(json.loads, open(OUT / "numeric_raw.jsonl", encoding="utf-8"))}
    done = {q for q, r in raw.items() if r.get("s1_wrongdoc")}
    corpus = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    ci = {r["chunk_id"]: r for r in corpus.to_dict("records")}
    by_sec = {}
    for r in ci.values():
        by_sec.setdefault(r["section_path"], []).append(r)
    rng = random.Random(42)
    wd = {}
    for x in its:
        if x["qid"] in done:
            continue
        figs = sorted({f for v in key[x["qid"]]["values"] for f in v2.figures(v)})
        g = ci[x["gold_chunk_ids"][0]] if x["gold_chunk_ids"] else None
        pool = [] if g is None else [c for c in by_sec.get(g["section_path"], []) if c["chunk_id"] not in x["gold_chunk_ids"]
                                     and (c["corp_name"] not in x["corp"] or c["fiscal_year"] not in x["fiscal_year"])
                                     and not any(f in c["text"] for f in figs)]
        rng.shuffle(pool)
        wd[x["qid"]] = pool[:5]
    wq = [x for x in its if wd.get(x["qid"])]
    llm = LLM(nq.MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    outs = llm.chat([[{"role": "user", "content": nq.prompt_s1(x["question"], [c["text"][:3000] for c in wd[x["qid"]]])}] for x in wq], sp, use_tqdm=False)
    with open(OUT / "wrongdoc_rest.jsonl", "w", encoding="utf-8") as f:
        for x, o in zip(wq, outs):
            f.write(json.dumps({"qid": x["qid"], "wrong_docs": [c["chunk_id"] for c in wd[x["qid"]]], "s1_wrongdoc": o.outputs[0].text},
                               ensure_ascii=False) + "\n")
    print(f"wrong-doc generated {len(wq)} (skipped already done {len(done)}, no pool {len(wd) - len(wq)})")


def grade():
    import pandas as pd
    from eval_corpus_a_diagnostics import mcnemar_exact
    from numeric_qa import evidence_numbers, parse_json
    from numeric_qa_norm import key_of
    from finsight.numbers import find_amounts, rel_close
    import numeric_qa_v2 as v2
    key = load_key()
    its = {x["qid"]: x for x in map(json.loads, open(DATA, encoding="utf-8"))}
    ctx = {c["qid"]: c for c in map(json.loads, open(OUT / "contexts.jsonl", encoding="utf-8"))}
    raw = [r for r in map(json.loads, open(OUT / "numeric_raw.jsonl", encoding="utf-8")) if r["qid"] in key]
    assert len(raw) == len(key) == 70
    grp_old = {"6계정 안": "6계정", "계정 확장": "계정 확장", "API 밖": "본문"}
    mismatch = [q for q in key if grp_old.get(its[q]["num_group"]) != key[q]["group"]]
    wdr = {r["qid"]: r for r in map(json.loads, open(OUT / "wrongdoc_rest.jsonl", encoding="utf-8"))}
    wrong = {r["qid"]: (r["s1_wrongdoc"], r["wrong_docs"], "12/6") for r in raw if r.get("s1_wrongdoc")}
    wrong.update({q: (r["s1_wrongdoc"], r["wrong_docs"], "12/7") for q, r in wdr.items()})
    ci = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id").text
    per = {}
    for r in raw:
        q = r["qid"]
        k, x = key[q], its[q]
        f = finals(r)
        sc = {c: correct(kv, t, k, q, x["type"]) for c, (kv, t) in f.items()}
        gold_in = bool(set(ctx[q]["chunk_ids"]) & set(x["gold_chunk_ids"]))
        use_tool = r["tool"]["key"] is not None
        txt = answer_text(r["s2_explain"]) if use_tool else answer_text(r["s1"])
        ev = evidence_numbers(ctx[q]["chunks"]) + ([abs(v) for v in find_amounts(r["tool"]["facts"] or "")] if use_tool else [])
        cl = [abs(c) for c in find_amounts(txt) if abs(c) >= 1e8]
        w = wrong.get(q)
        figs = {f2 for v in k["values"] for f2 in v2.figures(v)}
        per[q] = {"group": k["group"], "mode": k["mode"], "type": x["type"], "score": sc, "gold_in_top5": gold_in,
                  "tool_used": use_tool, "claims": len(cl), "unsupported": sum(not any(rel_close(c, e, 0.005) for e in ev) for c in cl),
                  "wrongdoc": None if w is None else {"refused": key_of(w[0]) is None, "run": w[2],
                                                      "answer_fig_in_docs": any(f2 in ci[c] for c in w[1] for f2 in figs)}}
    conds = list(next(iter(per.values()))["score"])
    res = {"key_sha256": hashlib.sha256(KEY.read_bytes()).hexdigest(), "group_mismatch_vs_items": mismatch, "groups": {}}
    for g in GROUPS + ("전체",):
        rows = [p for p in per.values() if g == "전체" or p["group"] == g]
        e = {"n": len(rows), "채점 방식": {m: sum(p["mode"] == m for p in rows) for m in ("단일", "모두", "회사+값")}}
        for c in conds:
            e[c] = sum(p["score"][c] for p in rows)
        e["OpenDART 조회 사용 (개선)"] = sum(p["tool_used"] for p in rows)
        inn = [p for p in rows if p["gold_in_top5"]]
        e["검색과 읽기"] = {"정답 청크 top-5 포함": len(inn), "포함일 때 RAG 정답": sum(p["score"]["RAG"] for p in inn),
                       "없을 때 n": len(rows) - len(inn), "없을 때 RAG 정답": sum(p["score"]["RAG"] for p in rows if not p["gold_in_top5"])}
        wd = [p["wrongdoc"] for p in rows if p["wrongdoc"]]
        e["틀린 문서"] = {"n": len(wd), "거부": sum(w["refused"] for w in wd), "숫자를 지어냄": sum(not w["refused"] for w in wd),
                      "12/6 생성": sum(w["run"] == "12/6" for w in wd), "정답 숫자가 든 문서": sum(w["answer_fig_in_docs"] for w in wd)}
        e["근거 없는 금액 (개선 S2 답)"] = [sum(p["unsupported"] for p in rows), sum(p["claims"] for p in rows)]
        res["groups"][g] = e
    import numpy as np
    sc = lambda c: np.array([per[q]["score"][c] for q in sorted(per)])  # noqa: E731
    res["mcnemar"] = {f"{b} vs {a}": {"b-a": int(sc(b).sum() - sc(a).sum()), "p": mcnemar_exact(sc(a), sc(b))["p"]}
                      for a, b in (("LLM 단독", "RAG"), ("RAG", "RAG + OpenDART (12/2 개선, 주 결과)"),
                                   ("RAG", "검색 RAG (단위 수정 근거, 보조)"))}
    res["items"] = per
    (OUT / "numeric_key.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage != "key":
        lock(stage)
    {"wrongdoc_gen": wrongdoc_gen, "grade": grade, "key": write_key}[stage]()
