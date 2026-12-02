"""I4: does fine-tuning on 사업보고서 hurt general Korean retrieval? Public KURE vs fine-tuned KURE (M3 hard, seed 42),
dense only, on benchmarks outside DART: AutoRAGRetrieval (114 queries / 720 docs) and Ko-StrategyQA (MTEB-ko, if
downloaded). Paired item bootstrap 95% CI (1,000, seed 42) of R@5 / MRR@10 differences. Report-only, run once,
nothing is selected with it. Documents longer than 512 tokens are truncated by the encoder (same for both models).
Usage: CUDA_VISIBLE_DEVICES=1 python scripts/i4_out_of_domain.py -> outputs/midterm/i4_out_of_domain.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_corpus_a_diagnostics import cluster_bootstrap  # noqa: E402

M = ROOT / "outputs/midterm"
MODELS = {"공개 KURE": "nlpai-lab/KURE-v1", "미세조정 KURE": str(M / "kure-m-hard")}


def autorag():
    c = pd.read_parquet(ROOT / "data/raw/autorag/corpus.parquet")
    q = pd.read_parquet(ROOT / "data/raw/autorag/qa.parquet")
    gold = [set(x for g in r for x in g) for r in q.retrieval_gt]
    return "AutoRAGRetrieval", c.doc_id.tolist(), c.contents.tolist(), q["query"].tolist(), gold


def kostrategy():
    d = ROOT / "data/raw/kostrategyqa"
    # Korean corpus/queries + dev qrels (the split MTEB-ko evaluates on)
    fc, fq, fr = [d / "corpus_ko.jsonl"], [d / "queries_ko.jsonl"], [d / "default_dev.jsonl"]
    fc, fq, fr = [[p for p in L if p.exists()] for L in (fc, fq, fr)]
    if not (fc and fq and fr):
        return None
    corpus = pd.concat([pd.read_json(p, lines=True) for p in fc])
    queries = pd.concat([pd.read_json(p, lines=True) for p in fq])
    qrels = pd.concat([pd.read_json(p, lines=True) for p in fr])
    idc = "_id" if "_id" in corpus else corpus.columns[0]
    qid = "_id" if "_id" in queries else queries.columns[0]
    rel = qrels.groupby(qrels.columns[0])[qrels.columns[1]].apply(lambda s: set(map(str, s))).to_dict()
    queries = queries[queries[qid].isin(rel)]
    txt = (corpus.get("title", "").fillna("") + " " + corpus["text"].fillna("")).str.strip() if "title" in corpus else corpus["text"]
    return "Ko-StrategyQA", corpus[idc].astype(str).tolist(), txt.tolist(), queries["text"].tolist(), [rel[i] for i in queries[qid]]


def main():
    from sentence_transformers import SentenceTransformer
    out = {}
    for loader in (autorag, kostrategy):
        b = loader()
        if b is None:
            out["Ko-StrategyQA"] = "not available (download failed)"
            continue
        name, ids, texts, qs, gold = b
        ids = np.array(ids)
        res, hits, rrs = {}, {}, {}
        for mname, path in MODELS.items():
            m = SentenceTransformer(path, device="cuda")
            m.max_seq_length = 512
            E = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            Q = m.encode(qs, batch_size=64, normalize_embeddings=True)
            S = Q @ E.T
            top = np.argsort(-S, axis=1)[:, :10]
            rk = [list(ids[t]) for t in top]
            h = np.array([bool(set(r[:5]) & g) for r, g in zip(rk, gold)], float)
            rr = np.array([next((1 / (i + 1) for i, d in enumerate(r) if d in g), 0.0) for r, g in zip(rk, gold)])
            hits[mname], rrs[mname] = h, rr
            res[mname] = {"R@1": float(np.mean([bool(set(r[:1]) & g) for r, g in zip(rk, gold)])), "R@5": float(h.mean()), "MRR@10": float(rr.mean())}
            del m
        cl = np.arange(len(qs))
        d5, dm = hits["미세조정 KURE"] - hits["공개 KURE"], rrs["미세조정 KURE"] - rrs["공개 KURE"]
        res["미세조정 - 공개"] = {"R@5": {"diff": float(d5.mean()), "ci95": cluster_bootstrap(d5, cl)["ci95"]},
                              "MRR@10": {"diff": float(dm.mean()), "ci95": cluster_bootstrap(dm, cl)["ci95"]}}
        out[name] = {"n_queries": len(qs), "n_docs": len(ids), **res}
        print(name, json.dumps(res, ensure_ascii=False))
    (M / "i4_out_of_domain.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
