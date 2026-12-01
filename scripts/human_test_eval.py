"""G4: run the pre-registered comparisons ONCE on the human-written new test (docs/human_test_protocol.md).

Stages (a lock file outputs/midterm/human_test/.ran_<stage> blocks a second run; --force only with a reason in
docs/decisions.md):
  retrieval  (project venv, GPU): systems of protocol section 3 on data/eval/human_test.jsonl -> retrieval.json
  numeric_gen (vLLM venv, GPU):   LLM alone / RAG / RAG + OpenDART on numeric items          -> numeric_raw.jsonl
  numeric_grade (project venv):   accuracy inside / outside the 6 OpenDART accounts          -> numeric.json
Usage: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/human_test_eval.py retrieval
       CUDA_VISIBLE_DEVICES=0 /mnt/urp_jwl_shared/bk/vllm-venv/bin/python scripts/human_test_eval.py numeric_gen
       .venv/bin/python scripts/human_test_eval.py numeric_grade
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs/midterm/human_test"
DATA = ROOT / "data/eval/human_test.jsonl"


def lock(stage, force):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f".ran_{stage}"
    if f.exists() and not force:
        sys.exit(f"{stage} already ran on the human test ({f.read_text().strip()}); see docs/human_test_protocol.md")
    h = hashlib.md5(DATA.read_bytes()).hexdigest()
    f.write_text(f"data md5 {h}")


def items():
    return [json.loads(l) for l in open(DATA, encoding="utf-8")]


def retrieval():
    import numpy as np
    import eval_v2
    from eval_corpus_a_diagnostics import cluster_bootstrap, hits, mcnemar_exact, metrics, rr
    its = [x for x in items() if x["type"] != 5 and x["gold_chunk_ids"]]
    env = eval_v2.Env("v1", "dev")
    env.q = [x["question"] for x in its]
    env.gold = [set(x["gold_chunk_ids"]) for x in its]
    env.types = np.array([x["type"] for x in its])
    env.origin = np.array([x["writer"] for x in its])
    env.clusters = np.arange(len(its))
    final = json.loads((eval_v2.M / "selection_v2.json").read_text())["chosen"]
    v1 = dict(eval_v2.BASE)
    cfg = {"공개 KURE + RRF + 필터": dict(v1, emb="public", rr="none"),
           "미세조정 KURE + RRF + 필터": dict(v1, rr="none"),
           "+ KLUE-RoBERTa 재정렬기": dict(v1, rr="klue-ft"),
           "+ bge 재정렬기 미세조정": dict(v1),
           "v2 최종": final,
           "공개 KURE + v2 규칙 + 같은 재정렬기": dict(final, emb="public")}
    R = {"Kiwi BM25": [env.topk(env.bm25(q), None, 10) for q in env.q]}
    R.update({k: env.run(c) for k, c in cfg.items()})
    res = {k: env.score(r) for k, r in R.items()}
    by = {}
    for k, r in R.items():
        for g, arr in (("type", env.types), ("writer", env.origin)):
            for v in sorted(set(arr)):
                ii = np.where(arr == v)[0]
                by[f"{k} | {g}={v}"] = metrics([r[i] for i in ii], [env.gold[i] for i in ii]) | {"n": len(ii)}
    paired = []
    for a, b in (("공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터"), ("미세조정 KURE + RRF + 필터", "+ KLUE-RoBERTa 재정렬기"),
                 ("공개 KURE + RRF + 필터", "+ bge 재정렬기 미세조정"), ("공개 KURE + v2 규칙 + 같은 재정렬기", "v2 최종"), ("Kiwi BM25", "미세조정 KURE + RRF + 필터")):
        e = {"a": a, "b": b}
        for k in (1, 5):
            ha, hb = hits(R[a], env.gold, k), hits(R[b], env.gold, k)
            e[f"R@{k}"] = {"diff": float(hb.mean() - ha.mean()), "mcnemar_p": mcnemar_exact(ha, hb)["p"],
                           "ci95": cluster_bootstrap(hb.astype(float) - ha.astype(float), env.clusters)["ci95"]}
        d = rr(R[b], env.gold) - rr(R[a], env.gold)
        e["MRR@10"] = {"diff": float(d.mean()), "ci95": cluster_bootstrap(d, env.clusters)["ci95"]}
        paired.append(e)
    top5 = {x["qid"]: R["v2 최종"][i][:5] for i, x in enumerate(its)}
    ctx = [{"qid": x["qid"], "chunk_ids": top5.get(x["qid"], []), "chunks": [env.texts[env.idx_of[c]] for c in top5.get(x["qid"], [])]}
           for x in its]
    (OUT / "contexts.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in ctx) + "\n")
    out = {"n_items_with_gold": len(its), "configs": {k: eval_v2.key(c) for k, c in cfg.items()}, "results": res,
           "breakdown": by, "paired": paired}
    (OUT / "retrieval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    (OUT / "rankings.json").write_text(json.dumps({"qids": [x["qid"] for x in its], "rankings": R}, ensure_ascii=False))
    print(json.dumps({k: {m: round(v[m], 3) for m in ("R@1", "R@5", "MRR@10")} for k, v in res.items()}, ensure_ascii=False, indent=1))


def numeric_gen():
    import numeric_qa as nq
    from vllm import LLM, SamplingParams
    its = [x for x in items() if x["type"] in (1, 2, 3, 5)]
    ctx = {c["qid"]: c for c in map(json.loads, open(OUT / "contexts.jsonl", encoding="utf-8"))}
    llm = LLM(nq.MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    def run(ps):
        return [o.outputs[0].text for o in llm.chat([[{"role": "user", "content": p}] for p in ps], sp, use_tqdm=False)]
    chunks = {x["qid"]: [c[:3000] for c in ctx.get(x["qid"], {"chunks": []})["chunks"]] for x in its}
    s0 = run([nq.prompt_s0(x["question"]) for x in its])
    s1 = run([nq.prompt_s1(x["question"], chunks[x["qid"]]) for x in its])
    plans = run([nq.prompt_plan(x["question"]) for x in its])
    fin = nq.load_fin()
    exe = [nq.execute(nq.parse_json(p), fin) for p in plans]
    need = [i for i, e in enumerate(exe) if e[0] is not None]
    expl = dict(zip(need, run([nq.prompt_explain(its[i]["question"], exe[i][1], chunks[its[i]["qid"]]) for i in need])))
    with open(OUT / "numeric_raw.jsonl", "w", encoding="utf-8") as f:
        for i, x in enumerate(its):
            f.write(json.dumps({"qid": x["qid"], "s0": s0[i], "s1": s1[i], "plan": plans[i],
                                "tool": {"key": exe[i][0], "facts": exe[i][1], "trace": exe[i][2]}, "s2_explain": expl.get(i)},
                               ensure_ascii=False) + "\n")


def numeric_grade():
    from numeric_qa_norm import key_of
    from numeric_qa_unitfree import ok
    its = {x["qid"]: x for x in items()}
    raw = [json.loads(l) for l in open(OUT / "numeric_raw.jsonl", encoding="utf-8")]
    out = {}
    for grp, sel in (("6계정 안", lambda x: x["in_6_accounts"]), ("6계정 밖", lambda x: not x["in_6_accounts"]), ("전체", lambda x: True)):
        rows = [r for r in raw if its[r["qid"]]["type"] != 5 and its[r["qid"]]["answer_value"] is not None and sel(its[r["qid"]])]
        res = {"n": len(rows)}
        for s in ("s0", "s1", "s2"):
            vals = [(r["tool"]["key"] if s == "s2" and r["tool"]["key"] is not None else key_of(r["s1" if s == "s2" else s])) for r in rows]
            res[s] = {"strict": sum(ok(v, its[r["qid"]], False) for v, r in zip(vals, rows)),
                      "unitfree": sum(ok(v, its[r["qid"]], True) for v, r in zip(vals, rows)),
                      "answered": sum(v is not None for v in vals)}
        res["s2_used_tool"] = sum(r["tool"]["key"] is not None for r in rows)
        out[grp] = res
    una = [r for r in raw if its[r["qid"]]["type"] == 5]
    out["답 없는 질문 거절"] = {s: sum(key_of(r[s]) is None for r in una) for s in ("s0", "s1")} | {"n": len(una)}
    (OUT / "numeric.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    lock(stage, "--force" in sys.argv)
    {"retrieval": retrieval, "numeric_gen": numeric_gen, "numeric_grade": numeric_grade}[stage]()
