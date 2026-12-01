"""13-week analyses on the SAVED FinDartBench test rankings (outputs/midterm/rankings_test_final.json, the first and
only test run of the v1 comparison). Nothing is re-run on test and nothing here selects a model.

1. Difference-in-differences: (fine-tuned - public) R@5 gain among questions WITH a fiscal year minus the gain among
   questions WITHOUT one (and the same for company), with a cluster bootstrap over gold contexts (1,000, seed 42).
2. Disagreements: questions where only one of public KURE / fine-tuned KURE has the gold in its top-5, with the type
   of the wrong model's top-1 (other company / other fiscal year / same company other section) — dense and RRF+filter.
   A sample (seed 42) of "public right, fine-tuned wrong" is written for reading (full text only in outputs/, the
   docs copy keeps 80 characters of FinDartBench text: CC BY-NC, no redistribution).
3. Year-less questions with an ambiguous gold year: the gold chunk has a near-identical chunk (char 4-gram Jaccard >=
   0.8) in another fiscal year's report of the same company and section -> "ambiguous". R@5 on unambiguous ones only.
Usage: python scripts/analysis_13w.py -> outputs/midterm/analysis_13w.json, outputs/midterm/disagree_sample.md,
       docs/deliverables/disagree_sample_80.md
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from eval_corpus_a_retrieval import FDB_TO_DART  # noqa: E402,F401
from eval_findartbench_retrieval import load  # noqa: E402
from finsight.query_meta import extract  # noqa: E402

M = ROOT / "outputs/midterm"
P = ROOT / "outputs/proposal"
RANGE = {2022, 2023, 2024}


def boot_did(d, grp, clusters, n=1000, seed=42):
    """CI of mean(d | grp) - mean(d | ~grp), resampling clusters."""
    rng = np.random.default_rng(seed)
    cl = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in cl}
    stat = d[grp].mean() - d[~grp].mean()
    bs = []
    for _ in range(n):
        ii = np.concatenate([idx[c] for c in rng.choice(cl, len(cl), replace=True)])
        g = grp[ii]
        if g.any() and (~g).any():
            bs.append(d[ii][g].mean() - d[ii][~g].mean())
    def grp_ci(mask):
        b = []
        for _ in range(n):
            ii = np.concatenate([idx[c] for c in rng.choice(cl, len(cl), replace=True)])
            g = mask[ii]
            if g.any():
                b.append(d[ii][g].mean())
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    ci_with, ci_without = grp_ci(grp), grp_ci(~grp)
    return {"ci95_with": ci_with, "ci95_without": ci_without,
            "diff_in_diff": float(stat), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "gain_with": float(d[grp].mean()), "gain_without": float(d[~grp].mean()), "n_with": int(grp.sum()), "n_without": int((~grp).sum())}


def grams(t, k=4):
    t = "".join(t.split())
    return {t[i:i + k] for i in range(max(0, len(t) - k + 1))}


def main():
    corpus = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    ci = corpus.set_index("chunk_id")
    mapping = json.loads((P / "corpus_a_mapping.json").read_text())["contexts"]
    fdb = load(ROOT / "data/raw/findartbench/data.jsonl")
    sp = json.loads((P / "splits.json").read_text())
    so = {qid: s for s in ("train", "dev", "test") for qid in sp[s]["question_ids"]}
    fdb["split"] = fdb.id.map(so)
    fdb = fdb[fdb.ctx_id.map(lambda c: mapping[c]["mapped"])]
    Q = fdb[fdb.split == "test"].reset_index(drop=True)
    R = json.loads((M / "rankings_test_final.json").read_text())
    assert [str(x) for x in R["qids"]] == [str(x) for x in Q.id], "question order differs from the saved rankings"
    gold = [set(mapping[c]["gold"]) for c in Q.ctx_id]
    clusters = Q.ctx_id.to_numpy()
    meta = [extract(q, report_rule=None) for q in Q.question]
    has_year = np.array([bool(set(m["fiscal_years"]) & RANGE) for m in meta])
    has_comp = np.array([bool(m["companies"]) for m in meta])
    out = {"n": len(Q)}

    def hit(rk, k=5):
        return np.array([bool(set(r[:k]) & g) for r, g in zip(rk, gold)], float)

    # 1. difference in differences
    did = {}
    for cfg in ("dense", "RRF+filter"):
        a, b = R["rankings"][f"KURE-v1 공개 | {cfg}"], R["rankings"][f"M3 hard | {cfg}"]
        d = hit(b) - hit(a)
        did[cfg] = {"year": boot_did(d, has_year, clusters), "company": boot_did(d, has_comp, clusters)}
    out["diff_in_diff_R@5"] = did

    # 2. disagreements
    def top1_type(r, g):
        if not r:
            return "none"
        t = ci.loc[r[0]]
        g0 = ci.loc[sorted(g)[0]]
        if r[0] in g:
            return "correct"
        if t.corp_name != g0.corp_name:
            return "다른 회사"
        if t.fiscal_year != g0.fiscal_year and t.section_path in {ci.loc[x, "section_path"] for x in g}:
            return "다른 사업연도"
        return "같은 회사 다른 섹션·청크"
    dis = {}
    samples = []
    for cfg in ("dense", "RRF+filter"):
        a, b = R["rankings"][f"KURE-v1 공개 | {cfg}"], R["rankings"][f"M3 hard | {cfg}"]
        ha, hb = hit(a), hit(b)
        pub_only = np.where((ha == 1) & (hb == 0))[0]
        ft_only = np.where((ha == 0) & (hb == 1))[0]
        conf_all = {name: Counter(top1_type(rk[i], gold[i]) for i in range(len(Q))) for name, rk in (("public", a), ("fine-tuned", b))}
        dis[cfg] = {"public_right_ft_wrong": int(len(pub_only)), "ft_right_public_wrong": int(len(ft_only)),
                    "ft_top1_type_when_public_only": dict(Counter(top1_type(b[i], gold[i]) for i in pub_only)),
                    "public_top1_type_when_ft_only": dict(Counter(top1_type(a[i], gold[i]) for i in ft_only)),
                    "pub_only_has_company": int(has_comp[pub_only].sum()), "pub_only_has_year": int(has_year[pub_only].sum()),
                    "ft_only_has_company": int(has_comp[ft_only].sum()), "ft_only_has_year": int(has_year[ft_only].sum()),
                    "top1_confusion_share_all": {n: {k: round(v / len(Q), 3) for k, v in c.items()} for n, c in conf_all.items()}}
        if cfg == "dense":
            rng = random.Random(42)
            for i in rng.sample(list(pub_only), min(40, len(pub_only))):
                samples.append((i, a[i], b[i]))
    out["disagreements"] = dis

    # 3. year-less questions with an ambiguous gold year
    by_cs = defaultdict(list)
    for r in corpus.itertuples():
        by_cs[(r.corp_name, r.section_path)].append(r)
    amb = np.zeros(len(Q), bool)
    for i in np.where(~has_year)[0]:
        for gid in gold[i]:
            g = ci.loc[gid]
            gg = grams(g.text)
            for r in by_cs[(g.corp_name, g.section_path)]:
                if r.fiscal_year != g.fiscal_year:
                    o = grams(r.text)
                    if gg and len(gg & o) / len(gg | o) >= 0.8:
                        amb[i] = True
                        break
            if amb[i]:
                break
    clear = ~has_year & ~amb
    yr = {"n_yearless": int((~has_year).sum()), "n_ambiguous_year": int(amb.sum()), "n_yearless_clear": int(clear.sum())}
    for cfg in ("dense", "RRF+filter"):
        for name in ("KURE-v1 공개", "M3 hard"):
            h = hit(R["rankings"][f"{name} | {cfg}"])
            yr[f"{name} | {cfg}"] = {"yearless_all": float(h[~has_year].mean()), "yearless_ambiguous": float(h[amb].mean()),
                                     "yearless_clear": float(h[clear].mean()), "with_year": float(h[has_year].mean())}
    out["yearless_ambiguity"] = yr
    (M / "analysis_13w.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    # reading sheet
    def show(i, a, b, cut=None):
        c = (lambda s: s if cut is None or len(s) <= cut else s[:cut] + "…")
        g0 = sorted(gold[i])[0]
        L = [f"### {Q.id[i]} — {c(Q.question[i])}", "",
             f"- 회사 표기: {'있음' if has_comp[i] else '없음'} · 연도 표기: {'있음' if has_year[i] else '없음'}",
             f"- 정답 `{g0}` {ci.loc[g0, 'corp_name']} FY{ci.loc[g0, 'fiscal_year']} · {ci.loc[g0, 'section_path']}",
             f"  > {c(ci.loc[g0, 'text'][:400].replace(chr(10), ' '))}",
             f"- 미세조정 1위 `{b[0]}` {ci.loc[b[0], 'corp_name']} FY{ci.loc[b[0], 'fiscal_year']} · {ci.loc[b[0], 'section_path']} → {top1_type(b, gold[i])}",
             f"  > {c(ci.loc[b[0], 'text'][:400].replace(chr(10), ' '))}",
             f"- 공개 모델 정답 순위: {next(k + 1 for k, x in enumerate(a) if x in gold[i])}",
             "- 유형(Claude 1차): ", "- 팀 판정(동의/수정): ", ""]
        return L
    head = ["# 공개 KURE는 맞히고 미세조정 KURE는 틀린 문항 (FinDartBench test, dense, 무작위 40건, seed 42)", "",
            f"전체 {dis['dense']['public_right_ft_wrong']}건 중 40건. 저장된 test 순위만 읽었다(재실행 없음).", ""]
    full = head + [l for i, a, b in samples for l in show(i, a, b)]
    (M / "disagree_sample.md").write_text("\n".join(full), encoding="utf-8")
    short = head[:2] + ["FinDartBench(CC BY-NC 4.0, 재배포 금지) 질문·문단은 앞 80자만 남겼다. 전체는 서버 `outputs/midterm/disagree_sample.md`.", ""] + \
        [l for i, a, b in samples for l in show(i, a, b, cut=80)]
    (ROOT / "docs/deliverables/disagree_sample_80.md").write_text("\n".join(short), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items()}, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
