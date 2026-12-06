"""Paired R@5 comparisons of protocol section 3a on the two stored test sets (12/6, before the human-test run).
Reads ONLY the saved first-use rankings (no model is run, no test is re-run):
  own test   outputs/midterm/rankings_evalset_v1_test.json  (134 items, bootstrap over items)
  FDB test   outputs/midterm/rankings_test_final.json       (1,947 questions, bootstrap over the 68 gold contexts)
Comparisons (same as the human test): fine-tuned vs public KURE (RRF + filter); each trained reranker vs no reranker
and vs the untrained bge reranker, all on fine-tuned KURE + RRF + filter. Also the year / company subgroups used when
the three sets disagree in direction, and the top-1 "other company" share (dense and RRF + filter).
The stored embedding pair must reproduce the numbers in results.md (+15.7 [+9.0, +22.4], +1.0 [-1.3, +3.1]).
Usage: .venv/bin/python scripts/three_set_pairs.py -> outputs/midterm/three_set_pairs.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from eval_corpus_a_diagnostics import cluster_bootstrap, mcnemar_exact  # noqa: E402
from finsight.query_meta import extract  # noqa: E402

M = ROOT / "outputs/midterm"
P = ROOT / "outputs/proposal"
RANGE = {2022, 2023, 2024}
# comparison name -> (a, b) in human-test system names; b - a
PAIRS = {"임베딩: 미세조정 KURE − 공개 KURE (RRF + 필터)": ("공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터"),
         "재정렬기: KLUE-RoBERTa (학습) − 재정렬 없음": ("미세조정 KURE + RRF + 필터", "+ KLUE-RoBERTa 재정렬기"),
         "재정렬기: bge 미세조정 − 재정렬 없음": ("미세조정 KURE + RRF + 필터", "+ bge 재정렬기 미세조정"),
         "재정렬기: KLUE-RoBERTa (학습) − bge (학습 없음)": ("+ bge 재정렬기 (학습 없음)", "+ KLUE-RoBERTa 재정렬기"),
         "재정렬기: bge 미세조정 − bge (학습 없음)": ("+ bge 재정렬기 (학습 없음)", "+ bge 재정렬기 미세조정"),
         "참고: bge (학습 없음) − 재정렬 없음": ("미세조정 KURE + RRF + 필터", "+ bge 재정렬기 (학습 없음)")}
STORED = {"own": {"공개 KURE + RRF + 필터": "KURE-v1 공개 | RRF+filter", "미세조정 KURE + RRF + 필터": "M3 hard (dev 선택) | RRF+filter",
                  "+ bge 재정렬기 (학습 없음)": "M3 hard (dev 선택) | RRF+filter+bge-zero",
                  "+ KLUE-RoBERTa 재정렬기": "M3 hard (dev 선택) | RRF+filter+klue-ft",
                  "+ bge 재정렬기 미세조정": "M3 hard (dev 선택) | RRF+filter+bge-ft",
                  "공개 KURE (dense)": "KURE-v1 공개 | dense", "미세조정 KURE (dense)": "M3 hard (dev 선택) | dense"},
          "fdb": {"공개 KURE + RRF + 필터": "KURE-v1 공개 | RRF+filter", "미세조정 KURE + RRF + 필터": "M3 hard | RRF+filter",
                  "+ bge 재정렬기 (학습 없음)": "M3 hard | RRF+filter+bge-zero", "+ KLUE-RoBERTa 재정렬기": "M3 hard | RRF+filter+klue-ft",
                  "+ bge 재정렬기 미세조정": "M3 hard | RRF+filter+bge-ft",
                  "공개 KURE (dense)": "KURE-v1 공개 | dense", "미세조정 KURE (dense)": "M3 hard | dense"}}


def hit5(rk, gold):
    return np.array([bool(set(r[:5]) & g) for r, g in zip(rk, gold)])


def other_company_share(rk, gold, corp):
    """Share of questions whose top-1 chunk is from a company not among the gold chunks' companies (analysis_13w rule
    uses the first gold chunk's company; identical for single-company gold, kinder for two-company questions)."""
    out = []
    for r, g in zip(rk, gold):
        gc = {corp[x] for x in g if x in corp}
        out.append(bool(r) and r[0] not in g and r[0] in corp and corp[r[0]] not in gc)
    return float(np.mean(out))


def compare(R, gold, clusters, sysmap, has_year=None, has_comp=None):
    out = {}
    for name, (a, b) in PAIRS.items():
        ha, hb = hit5(R[sysmap[a]], gold), hit5(R[sysmap[b]], gold)
        d = hb.astype(float) - ha.astype(float)
        e = {"a": a, "b": b, "n": len(d), "R@5_a": float(ha.mean()), "R@5_b": float(hb.mean()), "diff": float(d.mean()),
             "ci95": cluster_bootstrap(d, clusters)["ci95"], "mcnemar_p": mcnemar_exact(ha, hb)["p"],
             "discordant": float((ha != hb).mean())}
        sub = {}
        for gname, mask in (("연도", has_year), ("회사", has_comp)):
            if mask is None:
                continue
            for lab, mk in ((f"{gname} 있음", mask), (f"{gname} 없음", ~mask)):
                if mk.sum() == 0:
                    sub[lab] = {"n": 0}
                    continue
                sub[lab] = {"n": int(mk.sum()), "diff": float(d[mk].mean()), "ci95": cluster_bootstrap(d[mk], clusters[mk])["ci95"]}
        e["subgroups"] = sub
        out[name] = e
    return out


def meta_masks(questions):
    meta = [extract(q, report_rule=None) for q in questions]
    return (np.array([bool(set(m["fiscal_years"]) & RANGE) for m in meta]), np.array([bool(m["companies"]) for m in meta]))


def main():
    corpus = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    corp = dict(zip(corpus.chunk_id, corpus.corp_name))
    res = {}
    # own test (evalset v1 test, items with gold; same order as the stored rankings)
    R = json.loads((M / "rankings_evalset_v1_test.json").read_text())
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8"))}
    q = [its[i] for i in R["qids"]]
    gold = [set(x["gold_chunk_ids"]) for x in q]
    hy, hc = meta_masks([x["question"] for x in q])
    own = compare(R["rankings"], gold, np.arange(len(q)), STORED["own"], hy, hc)
    res["own"] = {"name": "LLM 생성 자체 평가셋 test", "n": len(q), "pairs": own,
                  "other_company_top1": {k: other_company_share(R["rankings"][STORED["own"][k]], gold, corp)
                                         for k in ("공개 KURE (dense)", "미세조정 KURE (dense)", "공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터")}}
    # FinDartBench test (same loading as scripts/analysis_13w.py)
    from eval_findartbench_retrieval import load
    mapping = json.loads((P / "corpus_a_mapping.json").read_text())["contexts"]
    fdb = load(ROOT / "data/raw/findartbench/data.jsonl")
    sp = json.loads((P / "splits.json").read_text())
    so = {qid: s for s in ("train", "dev", "test") for qid in sp[s]["question_ids"]}
    fdb["split"] = fdb.id.map(so)
    fdb = fdb[fdb.ctx_id.map(lambda c: mapping[c]["mapped"])]
    Q = fdb[fdb.split == "test"].reset_index(drop=True)
    R = json.loads((M / "rankings_test_final.json").read_text())
    assert [str(x) for x in R["qids"]] == [str(x) for x in Q.id]
    gold = [set(mapping[c]["gold"]) for c in Q.ctx_id]
    hy, hc = meta_masks(list(Q.question))
    f = compare(R["rankings"], gold, Q.ctx_id.to_numpy(), STORED["fdb"], hy, hc)
    res["fdb"] = {"name": "FinDartBench test", "n": len(Q), "pairs": f,
                  "other_company_top1": {k: other_company_share(R["rankings"][STORED["fdb"][k]], gold, corp)
                                         for k in ("공개 KURE (dense)", "미세조정 KURE (dense)", "공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터")}}
    # consistency with the stored first-use numbers
    e = res["own"]["pairs"]["임베딩: 미세조정 KURE − 공개 KURE (RRF + 필터)"]
    assert round(100 * e["diff"], 1) == 15.7 and [round(100 * x, 1) for x in e["ci95"]] == [9.0, 22.4], e
    e = res["fdb"]["pairs"]["임베딩: 미세조정 KURE − 공개 KURE (RRF + 필터)"]
    assert round(100 * e["diff"], 1) == 1.0 and [round(100 * x, 1) for x in e["ci95"]] == [-1.3, 3.1], e
    (M / "three_set_pairs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for s in ("own", "fdb"):
        print(res[s]["name"], res[s]["n"], {k: round(v, 3) for k, v in res[s]["other_company_top1"].items()})
        for k, v in res[s]["pairs"].items():
            print(f"  {k}: {100 * v['diff']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]  disc {v['discordant']:.2f}")


if __name__ == "__main__":
    main()
