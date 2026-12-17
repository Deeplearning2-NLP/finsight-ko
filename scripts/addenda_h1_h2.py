"""Report addenda H1 (why BM25 is 0.078) and H2 (reranker decomposition check). Post-hoc (12/15).
Reads the stored rankings of the 12/6 human run and the stored own-test / FinDartBench rankings; the only new rankings
are BM25 + filter and dense + filter (no RRF) on the 90 human items, from cached scores (no model is retrained).
Paired bootstrap 1,000, seed 42 (FinDartBench: 68 gold contexts). -> outputs/midterm/addenda/h1.json, h2.json
Usage: .venv/bin/python scripts/addenda_h1_h2.py"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import eval_v2  # noqa: E402
from eval_corpus_a_diagnostics import cluster_bootstrap, hits, mcnemar_exact, rr  # noqa: E402
from eval_corpus_a_retrieval import grams  # noqa: E402
from finsight.query_meta import extract  # noqa: E402
from finsight.numbers import find_amounts  # noqa: E402
from human_test_numeric_key import load_key  # noqa: E402
from numeric_qa_v2 import figures  # noqa: E402

M = ROOT / "outputs/midterm"
A = M / "addenda"
NB = 1000
BM, FT, PUB, KL = "Kiwi BM25", "미세조정 KURE + RRF + 필터", "공개 KURE + RRF + 필터", "+ KLUE-RoBERTa 재정렬기"
TYPES = {1: "단일 수치", 2: "연도 비교", 3: "기업 비교", 4: "서술"}


def paired(a, b, cl, n=NB):
    d = np.asarray(b, float) - np.asarray(a, float)
    return {"diff": float(d.mean()), "ci95": cluster_bootstrap(d, cl, n)["ci95"]}


def h1():
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    S = json.loads((M / "human_test/rankings.json").read_text())
    qids, R = S["qids"], dict(S["rankings"])
    X = [its[q] for q in qids]
    gold = [set(x["gold_chunk_ids"]) for x in X]
    types = np.array([x["type"] for x in X])
    env = eval_v2.Env("v1", "dev")
    env.q = [x["question"] for x in X]
    for e in ("public", "m3"):
        env.dense_prepare(e, env.q)
    masks = []
    for q in env.q:
        m = extract(q, report_rule=None)
        masks.append(env.mask(set(m["companies"]), set(m["fiscal_years"])))
    assert [env.topk(env.bm25(q), None, 10) for q in env.q] == R[BM], "stored BM25 ranking not reproduced"
    R["Kiwi BM25 + 필터"] = [env.topk(env.bm25(q), m, 10) for q, m in zip(env.q, masks)]
    for n, e in (("공개 KURE dense + 필터", "public"), ("미세조정 KURE dense + 필터", "m3")):
        R[n] = [env.topk(env._dense[e][q].astype(np.float32), m, 10) for q, m in zip(env.q, masks)]
    cl = np.arange(len(X))
    out = {"n": len(X), "filter_candidates": {"corpus": len(env.ids), "median": float(np.median([m.sum() for m in masks]))}, "systems": {}}
    for n in (BM, "Kiwi BM25 + 필터", "공개 KURE dense + 필터", "미세조정 KURE dense + 필터", PUB, FT, KL):
        h, r = hits(R[n], gold, 5), rr(R[n], gold)
        out["systems"][n] = {"R@5": float(h.mean()), "hits": int(h.sum()), "MRR@10": float(r.mean()),
                             "by_type_R@5": {TYPES[t]: [int(h[types == t].sum()), int((types == t).sum())] for t in TYPES}}
    P = [(BM, "Kiwi BM25 + 필터"), ("Kiwi BM25 + 필터", "공개 KURE dense + 필터"), ("Kiwi BM25 + 필터", "미세조정 KURE dense + 필터"),
         ("공개 KURE dense + 필터", "미세조정 KURE dense + 필터"), ("Kiwi BM25 + 필터", PUB), ("Kiwi BM25 + 필터", FT), (PUB, FT)]
    out["paired"] = [{"a": a, "b": b, "R@5": paired(hits(R[a], gold, 5), hits(R[b], gold, 5), cl) |
                      {"p": mcnemar_exact(hits(R[a], gold, 5), hits(R[b], gold, 5))["p"]},
                      "MRR@10": paired(rr(R[a], gold), rr(R[b], gold), cl)} for a, b in P]
    # --- company / year of the BM25 top-5
    cy = lambda c: (env.corp_arr[env.idx_of[c]], int(env.year_arr[env.idx_of[c]]))  # noqa: E731
    gcy = [{cy(c) for c in g} for g in gold]
    gco = [{c for c, _ in s} for s in gcy]

    def loc(r):
        a = np.array([[cy(c) in g for c in x[:5]] for x, g in zip(r, gcy)])
        b = np.array([[cy(c)[0] in g for c in x[:5]] for x, g in zip(r, gco)])
        return {"chunk_share_gold_company": float(b.mean()), "chunk_share_gold_company_year": float(a.mean()),
                "items_no_gold_company_in_top5": int((~b.any(1)).sum()), "items_no_gold_company_year_in_top5": int((~a.any(1)).sum())}
    out["top5_location"] = {n: loc(R[n]) for n in (BM, "Kiwi BM25 + 필터", FT)}
    # --- best gold rank of BM25
    rk = []
    for q, m, g in zip(env.q, masks, gold):
        s = env.bm25(q)
        best = max(s[env.idx_of[c]] for c in g)
        rk.append((int((s > best).sum()) + 1, int((s[m] > best).sum()) + 1, any(m[env.idx_of[c]] for c in g)))
    out["bm25_best_gold_rank"] = {"median_no_filter": float(np.median([a for a, _, _ in rk])),
                                  "median_filter": float(np.median([b for _, b, _ in rk])), "gold_in_filter": sum(c for *_, c in rk)}
    # --- relaxed judgement
    key = load_key()
    G = {}

    def gr(c):
        if c not in G:
            G[c] = set(grams(env.texts[env.idx_of[c]]))
        return G[c]
    figs = []
    for x in X:
        v = [] if x["type"] == 4 else [abs(a) for a in find_amounts(x["answer_text"])] + [abs(a) for a in key[x["qid"]]["values"]]
        v += [float(n.replace(",", "")) for n in re.findall(r"(\d[\d,]*)\s*명", x["answer_text"])] if x["type"] != 4 else []
        figs.append({f for a in v if a >= 1000 for f in figures(a) if len(f.replace(",", "")) >= 4})
    norm = lambda s: re.sub(r"\s+", "", s)  # noqa: E731
    txt = [norm(env.texts[i]) for i in range(len(env.texts))]
    jac = lambda a, b: len(a & b) / max(1, len(a | b))  # noqa: E731

    def same(i, c):
        j = max(jac(gr(c), gr(g)) for g in gold[i]) >= 0.8
        t = env.texts[env.idx_of[c]]
        f = any(re.search(r"(?<![\d,])" + re.escape(y) + r"(?![\d,])", t) for y in figs[i])
        s = X[i]["type"] == 4 and norm(X[i]["answer_text"]) in txt[env.idx_of[c]]
        return {"jaccard": bool(j), "answer": bool(f or s)}
    rel, hitrel = {}, {}
    for n in (BM, "Kiwi BM25 + 필터", PUB, FT, KL):
        h = hits(R[n], gold, 5)
        new, det = h.copy(), []
        newcy = h.copy()
        for i in np.where(~h)[0]:
            m = [(c, same(i, c)) for c in R[n][i][:5]]
            m = [(c, s) for c, s in m if s["jaccard"] or s["answer"]]
            if m:
                new[i] = True
                ok = any(cy(c) in gcy[i] for c, _ in m)
                okc = any(cy(c)[0] in gco[i] for c, _ in m)
                newcy[i] |= okc
                det.append({"qid": qids[i], "type": TYPES[int(types[i])], "jaccard": any(s["jaccard"] for _, s in m),
                            "answer": any(s["answer"] for _, s in m), "same_company_year": ok, "same_company": okc,
                            "chunks": [{"id": c, "corp": cy(c)[0], "year": cy(c)[1], **s} for c, s in m]})
        hitrel[n] = (h, new, newcy)
        rel[n] = {"missed": int((~h).sum()), "missed_with_same_content": len(det), "by_jaccard": sum(d["jaccard"] for d in det),
                  "by_answer": sum(d["answer"] for d in det), "same_company_year": sum(d["same_company_year"] for d in det),
                  "same_company_other_year": sum(d["same_company"] and not d["same_company_year"] for d in det),
                  "other_company_only": sum(not d["same_company"] for d in det),
                  "R@5": float(h.mean()), "R@5_relaxed": float(new.mean()), "change": paired(h, new, cl),
                  "R@5_relaxed_same_company": float(newcy.mean()), "detail": det}
    out["relaxed"] = rel
    out["relaxed_items_with_figures"] = {"numeric_items": int((types != 4).sum()), "with_searchable_figure": sum(bool(f) for f in figs)}
    out["relaxed_paired"] = {f"{b} - {a}": paired(hitrel[a][1], hitrel[b][1], cl) for a, b in ((PUB, FT), (BM, FT), (FT, KL))}
    (A / "rankings_h1.json").write_text(json.dumps({"qids": qids, "rankings": {k: R[k] for k in R if k not in S["rankings"]}}, ensure_ascii=False))
    return out


def h2():
    from eval_findartbench_retrieval import load
    from three_set_pairs import STORED
    S = json.loads((M / "human_test/rankings.json").read_text())
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    sets = {"사람 test 90": (S["rankings"], [set(its[q]["gold_chunk_ids"]) for q in S["qids"]], np.arange(90), None)}
    r = json.loads((M / "rankings_evalset_v1_test.json").read_text())
    ev = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8"))}
    sets["자체 test 134"] = (r["rankings"], [set(ev[q]["gold_chunk_ids"]) for q in r["qids"]], np.arange(134), STORED["own"])
    mp = json.loads((ROOT / "outputs/proposal/corpus_a_mapping.json").read_text())["contexts"]
    f = json.loads((M / "rankings_test_final.json").read_text())
    ctx = {str(i): c for i, c in zip(*[load(ROOT / "data/raw/findartbench/data.jsonl")[k] for k in ("id", "ctx_id")])}
    cs = [ctx[str(q)] for q in f["qids"]]
    sets["FinDartBench test 1,947"] = (f["rankings"], [set(mp[c]["gold"]) for c in cs], np.array(cs), STORED["fdb"])
    Z, KF, BF = "+ bge 재정렬기 (학습 없음)", "+ KLUE-RoBERTa 재정렬기", "+ bge 재정렬기 미세조정"
    pairs = {"리랭킹 효과: bge(학습 없음) − 리랭킹 없음": (FT, Z), "학습 효과: KLUE(학습) − bge(학습 없음)": (Z, KF),
             "학습 효과: bge 파인튜닝 − bge(학습 없음)": (Z, BF)}
    out = {}
    for sn, (R, g, cl, mapn) in sets.items():
        nm = (lambda k: k) if mapn is None else mapn.get
        assert len(g) == len(cl)
        out[sn] = {}
        for pn, (a, b) in pairs.items():
            ra, rb = R[nm(a)], R[nm(b)]
            out[sn][pn] = {"n": len(g), "R@5_1000": paired(hits(ra, g, 5), hits(rb, g, 5), cl, 1000),
                           "R@5": paired(hits(ra, g, 5), hits(rb, g, 5), cl), "MRR@10": paired(rr(ra, g), rr(rb, g), cl)}
    return out


if __name__ == "__main__":
    A.mkdir(exist_ok=True)
    for n, fn in (("h1", h1), ("h2", h2)):
        o = fn()
        (A / f"{n}.json").write_text(json.dumps(o, ensure_ascii=False, indent=1))
        if n == "h1":
            o = json.loads(json.dumps(o))
            for v in o["relaxed"].values():
                v["detail"] = [(d["qid"], d["type"], "J" * d["jaccard"] + "A" * d["answer"], [(c["corp"], c["year"]) for c in d["chunks"]]) for d in v["detail"]]
            print(json.dumps({k: v for k, v in o.items() if k != "relaxed"}, ensure_ascii=False, indent=0))
            for k, v in o["relaxed"].items():
                print(k, {a: b for a, b in v.items() if a != "detail"})
                for d in v["detail"]: print("   ", d)
        else:
            for s, v in o.items():
                for p, e in v.items():
                    print(s, p, *[f"{k}: {100*e[k]['diff']:+.1f} [{100*e[k]['ci95'][0]:+.1f},{100*e[k]['ci95'][1]:+.1f}]" for k in ("R@5_1000", "R@5", "MRR@10")])
