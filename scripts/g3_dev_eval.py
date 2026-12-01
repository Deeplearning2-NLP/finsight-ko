"""G3: dev-only comparison of training-pair filters (rules fixed in docs/decisions.md 2026-12-01).
Embeddings (seed 42/43/44 each): full 4,646 (M3 hard) / f_rule / r_rule / f_judge / r_judge (see pair_filter_select.py).
For each: dense on FinDartBench dev 672 and evalset v1.1 dev, and the v2 final pipeline (filter, decomposition,
rerank 40) with the original bge-ft reranker. Rerankers (bge, seed 42) trained on f_rule / f_judge are compared inside
the v2 pipeline with the M3 hard embedding. No test split is touched.
Usage: CUDA_VISIBLE_DEVICES=0 FINSIGHT_EVALSET=evalset_v1_1 python scripts/g3_dev_eval.py -> outputs/midterm/g3_dev.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v2  # noqa: E402
from eval_corpus_a_diagnostics import metrics  # noqa: E402

M = eval_v2.M
final = json.loads((M / "selection_v2.json").read_text())["chosen"]
emb = {"full_s42": ("kure-m-hard", "emb_m_hard.npy"), "full_s43": ("kure-m-hard_s43", "emb_m_hard_s43.npy"),
       "full_s44": ("kure-m-hard_s44", "emb_m_hard_s44.npy")}
for v in ("f_rule", "r_rule", "f_judge", "r_judge"):
    for s in (42, 43, 44):
        emb[f"{v}_s{s}"] = (f"kure-m-{v}_s{s}", f"emb_m_{v}_s{s}.npy")
emb = {k: v for k, v in emb.items() if (M / v[1]).exists()}
for k, (d, f) in emb.items():
    eval_v2.EMB[k] = (str(M / d), M / f)
rr = {"bge-ft": M / "reranker-bge"}
for v in ("f_rule", "f_judge"):
    if (M / f"reranker-bge_{v}").exists():
        rr[f"bge-{v}"] = M / f"reranker-bge_{v}"
eval_v2.RERANKERS.update(rr)
out = {"embeddings": sorted(emb), "rerankers": sorted(rr)}
for data in ("fdb", "v1"):
    env = eval_v2.Env(data, "dev")
    res = {}
    for k in emb:
        env.dense_prepare(k, env.q)
        dense = [env.topk(env._dense[k][q].astype(np.float32), None, 10) for q in env.q]
        res[f"{k} | dense"] = metrics(dense, env.gold)
        res[f"{k} | v2+bge-ft"] = env.score(env.run(dict(final, emb=k)))
        print(data, k, round(res[f"{k} | dense"]["MRR@10"], 3), round(res[f"{k} | v2+bge-ft"]["MRR@10"], 3), flush=True)
    for name in rr:
        if name != "bge-ft":
            res[f"full_s42 | v2+{name}"] = env.score(env.run(dict(final, emb="full_s42", rr=name)))
    out[f"{data}_dev"] = {"n": len(env.q), "results": res}
# seed means
summ = {}
for data in ("fdb_dev", "v1_dev"):
    for v in ("full", "f_rule", "r_rule", "f_judge", "r_judge"):
        for kind in ("dense", "v2+bge-ft"):
            vals = [out[data]["results"][f"{v}_s{s} | {kind}"] for s in (42, 43, 44) if f"{v}_s{s} | {kind}" in out[data]["results"]]
            if vals:
                summ[f"{data} | {v} | {kind}"] = {m: (float(np.mean([x[m] for x in vals])), float(np.min([x[m] for x in vals])),
                                                     float(np.max([x[m] for x in vals]))) for m in ("R@1", "R@5", "MRR@10")} | {"seeds": len(vals)}
out["seed_mean_min_max"] = summ
(M / "g3_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for k, v in summ.items():
    print(k, {m: tuple(round(x, 3) for x in v[m]) for m in ("R@5", "MRR@10")})
