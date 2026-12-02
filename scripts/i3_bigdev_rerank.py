"""I3: reranker comparison on a bigger analysis dev (professor's question 5: FinDartBench dev has only 22 gold contexts).
Analysis dev = FinDartBench *train* split questions of the 10 evaluation companies mapped to corpus_a: 96 gold contexts
(all of them; the brief asked for >= 100 but only 96 exist), up to 8 questions per context (seed 42). These questions
were never used to train any compared model (asserted below: no overlap with M1 training-pair questions or chunks;
contexts disjoint from FinDartBench dev/test). Same candidates for every reranker: fine-tuned KURE + RRF + filter,
top 20 (the midterm pipeline). Rerankers: none / bge (no training) / KLUE-RoBERTa (seeds 42, 43, 44) /
bge fine-tuned (seeds 42, 43, 44). Cluster (gold context) bootstrap 95% CI of the difference to "none".
Analysis only: nothing here changes the human-test comparisons.
Usage: CUDA_VISIBLE_DEVICES=2 python scripts/i3_bigdev_rerank.py -> outputs/midterm/i3_bigdev_rerank.json"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_v2  # noqa: E402
from eval_corpus_a_diagnostics import cluster_bootstrap, hits, rr  # noqa: E402

M = eval_v2.M
P = ROOT / "outputs/proposal"
env = eval_v2.Env("fdb", "train")
# --- leakage asserts
pairs = pd.read_json(ROOT / "data/train/pairs_m1.jsonl", lines=True, dtype={"positive_id": str})
assert not set(pairs.anchor.str.strip()) & {q.strip() for q in env.q}, "FinDartBench train question in M1 training pairs"
assert not set(pairs.positive_id) & set(env.ids), "evaluation-corpus chunk in M1 training pairs"
sp = json.loads((P / "splits.json").read_text())
fdb_ctx = {}
mapping = json.loads((P / "corpus_a_mapping.json").read_text())["contexts"]
from eval_findartbench_retrieval import load  # noqa: E402
allq = load(ROOT / "data/raw/findartbench/data.jsonl")
ctx_of = dict(zip(allq.id, allq.ctx_id))
devtest_ctx = {ctx_of[q] for s in ("dev", "test") for q in sp[s]["question_ids"] if q in ctx_of}
assert not set(env.ctx) & devtest_ctx, "train context also in dev/test"
# --- stratified sample: every context, up to 8 questions
rng = random.Random(42)
by = {}
for i, c in enumerate(env.ctx):
    by.setdefault(c, []).append(i)
keep = sorted(i for c, ii in by.items() for i in rng.sample(ii, min(8, len(ii))))
env.q = [env.q[i] for i in keep]
env.gold = [env.gold[i] for i in keep]
clusters = np.array([env.ctx[i] for i in keep])
for name, d in (("klue-s43", "reranker-klue_s43"), ("klue-s44", "reranker-klue_s44"), ("bge-ft-s43", "reranker-bge_s43"), ("bge-ft-s44", "reranker-bge_s44")):
    eval_v2.RERANKERS[name] = M / d
base = dict(eval_v2.BASE)  # fine-tuned KURE + RRF + filter, top 20 (midterm pipeline)
names = {"재정렬 없음": "none", "bge (학습 없음)": "bge-zero", "KLUE-RoBERTa s42": "klue-ft", "KLUE-RoBERTa s43": "klue-s43",
         "KLUE-RoBERTa s44": "klue-s44", "bge 미세조정 s42": "bge-ft", "bge 미세조정 s43": "bge-ft-s43", "bge 미세조정 s44": "bge-ft-s44"}
R = {k: env.run(dict(base, rr=v)) for k, v in names.items() if v in ("none", "bge-zero") or Path(str(eval_v2.RERANKERS[v])).exists()}
res = {k: env.score(r) for k, r in R.items()}
paired = {}
for k in R:
    if k == "재정렬 없음":
        continue
    d5 = hits(R[k], env.gold, 5).astype(float) - hits(R["재정렬 없음"], env.gold, 5)
    dm = rr(R[k], env.gold) - rr(R["재정렬 없음"], env.gold)
    paired[k] = {"R@5": {"diff": float(d5.mean()), "ci95": cluster_bootstrap(d5, clusters)["ci95"]},
                 "MRR@10": {"diff": float(dm.mean()), "ci95": cluster_bootstrap(dm, clusters)["ci95"]}}
seed = {}
for fam in ("KLUE-RoBERTa", "bge 미세조정"):
    ks = [k for k in res if k.startswith(fam)]
    for m in ("R@5", "MRR@10"):
        v = [res[k][m] for k in ks]
        seed[f"{fam} | {m}"] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "seeds": len(v)}
out = {"n_questions": len(keep), "n_contexts": int(len(set(clusters))), "results": res, "paired_vs_none": paired, "seed_summary": seed}
(M / "i3_bigdev_rerank.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for k, v in res.items():
    print(f"{k:22s} R@5 {v['R@5']:.3f} MRR {v['MRR@10']:.3f}", paired.get(k, ""))
print(seed)
