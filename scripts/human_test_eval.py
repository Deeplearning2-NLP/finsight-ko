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
import os
# FINSIGHT_HT_DATA / FINSIGHT_HT_OUT: dry-run on own dev items (scripts/human_test_run.sh --dryrun); default = locked test
OUT = Path(os.environ.get("FINSIGHT_HT_OUT", ROOT / "outputs/midterm/human_test"))
DATA = Path(os.environ.get("FINSIGHT_HT_DATA", ROOT / "data/eval/human_test_v1.jsonl"))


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
    env.authoring = np.array([x.get("authoring", "원문 보기 전 작성") for x in its])  # 90번 = 원문 확인 후 작성
    env.clusters = np.arange(len(its))
    final = json.loads((eval_v2.M / "selection_v2.json").read_text())["chosen"]
    v1 = dict(eval_v2.BASE)
    cfg = {"공개 KURE + RRF + 필터": dict(v1, emb="public", rr="none"),
           "미세조정 KURE + RRF + 필터": dict(v1, rr="none"),
           "+ bge 재정렬기 (학습 없음)": dict(v1, rr="bge-zero"),  # 12/6 before the run (professor 12/4): same candidates / length
           "+ KLUE-RoBERTa 재정렬기": dict(v1, rr="klue-ft"),
           "+ bge 재정렬기 미세조정": dict(v1),
           "v2 최종": final,
           "공개 KURE + v2 규칙 + 같은 재정렬기": dict(final, emb="public")}
    R = {"Kiwi BM25": [env.topk(env.bm25(q), None, 10) for q in env.q]}
    R.update({k: env.run(c) for k, c in cfg.items()})
    res = {k: env.score(r) for k, r in R.items()}
    by = {}
    for k, r in R.items():
        for g, arr in (("type", env.types), ("writer", env.origin), ("authoring", env.authoring)):
            for v in sorted(set(arr)):
                ii = np.where(arr == v)[0]
                by[f"{k} | {g}={v}"] = metrics([r[i] for i in ii], [env.gold[i] for i in ii]) | {"n": len(ii)}
    paired = []
    for a, b in (("공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터"), ("미세조정 KURE + RRF + 필터", "+ KLUE-RoBERTa 재정렬기"),
                 ("미세조정 KURE + RRF + 필터", "+ bge 재정렬기 미세조정"), ("+ bge 재정렬기 (학습 없음)", "+ KLUE-RoBERTa 재정렬기"),
                 ("+ bge 재정렬기 (학습 없음)", "+ bge 재정렬기 미세조정"), ("미세조정 KURE + RRF + 필터", "+ bge 재정렬기 (학습 없음)"),
                 ("공개 KURE + RRF + 필터", "+ bge 재정렬기 미세조정"), ("공개 KURE + v2 규칙 + 같은 재정렬기", "v2 최종"), ("Kiwi BM25", "미세조정 KURE + RRF + 필터")):
        e = {"a": a, "b": b}
        for k in (1, 5):
            ha, hb = hits(R[a], env.gold, k), hits(R[b], env.gold, k)
            e[f"R@{k}"] = {"diff": float(hb.mean() - ha.mean()), "mcnemar_p": mcnemar_exact(ha, hb)["p"],
                           "ci95": cluster_bootstrap(hb.astype(float) - ha.astype(float), env.clusters)["ci95"]}
        d = rr(R[b], env.gold) - rr(R[a], env.gold)
        e["MRR@10"] = {"diff": float(d.mean()), "ci95": cluster_bootstrap(d, env.clusters)["ci95"]}
        paired.append(e)
    # analysis only (not a compared system, no conclusion): dense without filter, for the top-1 "other company" share
    dense = {}
    for name, emb in (("공개 KURE (dense, 필터 없음)", "public"), ("미세조정 KURE (dense, 필터 없음)", "m3")):
        env.dense_prepare(emb, env.q)
        dense[name] = [env.topk(env._dense[emb][q].astype(np.float32), None, 10) for q in env.q]
    top5 = {x["qid"]: R["v2 최종"][i][:5] for i, x in enumerate(its)}
    ctx = [{"qid": x["qid"], "chunk_ids": top5.get(x["qid"], []), "chunks": [env.texts[env.idx_of[c]] for c in top5.get(x["qid"], [])]}
           for x in its]
    (OUT / "contexts.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in ctx) + "\n")
    out = {"n_items_with_gold": len(its), "configs": {k: eval_v2.key(c) for k, c in cfg.items()}, "results": res,
           "breakdown": by, "paired": paired}
    (OUT / "retrieval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    (OUT / "rankings.json").write_text(json.dumps({"qids": [x["qid"] for x in its], "rankings": R, "analysis_dense": dense}, ensure_ascii=False))
    print(json.dumps({k: {m: round(v[m], 3) for m in ("R@1", "R@5", "MRR@10")} for k, v in res.items()}, ensure_ascii=False, indent=1))


def numeric_gen():
    """LLM alone / RAG / RAG + OpenDART. The OpenDART step uses the 12/2 planner + extended lookups
    (scripts/numeric_qa_v2.py, I1/I2, fixed before any human item was written); the midterm planner is kept as a
    reference row. I5: RAG on wrong documents (same section, other company / other year, no answer figure)."""
    import random
    import pandas as pd
    import numeric_qa as nq
    import numeric_qa_v2 as v2
    from vllm import LLM, SamplingParams
    its = [x for x in items() if x["type"] in (1, 2, 3, 5)]
    ctx = {c["qid"]: c for c in map(json.loads, open(OUT / "contexts.jsonl", encoding="utf-8"))}
    corpus = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    ci = {r["chunk_id"]: r for r in corpus.to_dict("records")}
    by_sec = {}
    for r in ci.values():
        by_sec.setdefault(r["section_path"], []).append(r)
    llm = LLM(nq.MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    def run(ps):
        return [o.outputs[0].text for o in llm.chat([[{"role": "user", "content": p}] for p in ps], sp, use_tqdm=False)]
    chunks = {x["qid"]: [c[:3000] for c in ctx.get(x["qid"], {"chunks": []})["chunks"]] for x in its}
    s0 = run([nq.prompt_s0(x["question"]) for x in its])
    s1 = run([nq.prompt_s1(x["question"], chunks[x["qid"]]) for x in its])
    # auxiliary (12/3, before the lock): same top-5 chunk ids, text from the unit-fixed corpus; ranking unchanged
    fixed = pd.read_json(ROOT / "data/processed/corpus_a_unitfix_AB.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id").text
    s1u = run([nq.prompt_s1(x["question"], [fixed[c][:3000] for c in ctx.get(x["qid"], {"chunk_ids": []})["chunk_ids"]]) for x in its])
    plans = run([nq.prompt_plan(x["question"]) for x in its])
    fin = nq.load_fin()
    old = [nq.execute(nq.parse_json(p), fin) for p in plans]
    new = [v2.execute_v2(x["question"], nq.parse_json(p), fin) for x, p in zip(its, plans)]
    need = [i for i, e in enumerate(new) if e[0] is not None]
    expl = dict(zip(need, run([nq.prompt_explain(its[i]["question"], new[i][1], chunks[its[i]["qid"]]) for i in need])))
    rng = random.Random(42)
    num_its = [x for x in its if x["type"] != 5 and x.get("answer_value") is not None]
    wd = {x["qid"]: v2.wrong_docs(x, by_sec, ci, rng) for x in num_its}
    wq = [x for x in num_its if wd[x["qid"]]]
    s1w = dict(zip([x["qid"] for x in wq], run([nq.prompt_s1(x["question"], [c["text"][:3000] for c in wd[x["qid"]]]) for x in wq])))
    with open(OUT / "numeric_raw.jsonl", "w", encoding="utf-8") as f:
        for i, x in enumerate(its):
            f.write(json.dumps({"qid": x["qid"], "s0": s0[i], "s1": s1[i], "s1_unitfix": s1u[i], "plan": plans[i],
                                "tool_old": {"key": old[i][0], "trace": old[i][2]},
                                "tool": {"key": new[i][0], "facts": new[i][1], "trace": new[i][2]}, "s2_explain": expl.get(i),
                                "wrong_docs": [c["chunk_id"] for c in wd.get(x["qid"], [])], "s1_wrongdoc": s1w.get(x["qid"])},
                               ensure_ascii=False, default=str) + "\n")


def numeric_grade():
    """Accuracy by numeric source group (6계정 안 / 계정 확장 / API 밖, from the sheet), both OpenDART planners, and the
    I5 checks: retrieval vs reading, wrong-document refusal, unsupported money claims."""
    from numeric_qa import evidence_numbers, parse_json
    from numeric_qa_norm import key_of
    from numeric_qa_unitfree import ok
    from finsight.numbers import find_amounts, rel_close
    its = {x["qid"]: x for x in items()}
    ctx = {c["qid"]: c for c in map(json.loads, open(OUT / "contexts.jsonl", encoding="utf-8"))}
    raw = [json.loads(l) for l in open(OUT / "numeric_raw.jsonl", encoding="utf-8")]
    out = {}
    num = [r for r in raw if its[r["qid"]]["type"] != 5 and its[r["qid"]]["answer_value"] is not None]
    for grp in ("6계정 안", "계정 확장", "API 밖", "미기재", "전체", "원문 확인 후 작성"):
        rows = [r for r in num if grp == "전체" or its[r["qid"]].get("num_group") == grp
                or (grp == "원문 확인 후 작성" and its[r["qid"]].get("authoring") == grp)]
        if not rows:
            continue
        x = lambda r: its[r["qid"]]  # noqa: E731
        res = {"n": len(rows)}
        cols = {"LLM 단독": [key_of(r["s0"]) for r in rows], "RAG": [key_of(r["s1"]) for r in rows],
                "RAG + OpenDART (중간 방식)": [r["tool_old"]["key"] if r["tool_old"]["key"] is not None else key_of(r["s1"]) for r in rows],
                "RAG + OpenDART (12/2 개선, 주 결과)": [r["tool"]["key"] if r["tool"]["key"] is not None else key_of(r["s1"]) for r in rows],
                "검색 RAG (단위 수정 근거, 보조)": [key_of(r["s1_unitfix"]) for r in rows]}
        for k, vals in cols.items():
            res[k] = {"정답": sum(ok(v, x(r), False) for v, r in zip(vals, rows)),
                      "자릿수 무시 정답": sum(ok(v, x(r), True) for v, r in zip(vals, rows)), "답함": sum(v is not None for v in vals)}
        res["OpenDART 조회 사용 (개선)"] = sum(r["tool"]["key"] is not None for r in rows)
        inn = [r for r in rows if set(ctx.get(r["qid"], {"chunk_ids": []})["chunk_ids"]) & set(x(r)["gold_chunk_ids"])]
        oth = [r for r in rows if r not in inn]
        res["검색: 정답 청크 top-5 포함"] = len(inn)
        res["읽기: 포함일 때 RAG 정답"] = sum(ok(key_of(r["s1"]), x(r), False) for r in inn)
        res["읽기: 없을 때 RAG 정답"] = sum(ok(key_of(r["s1"]), x(r), False) for r in oth)
        w = [r for r in rows if r.get("s1_wrongdoc")]
        wv = [key_of(r["s1_wrongdoc"]) for r in w]
        res["틀린 문서 시험 n"] = len(w)
        res["틀린 문서: 거부"] = sum(v is None for v in wv)
        res["틀린 문서: 숫자를 지어냄"] = sum(v is not None for v in wv)
        claims = unsup = 0
        for r in rows:
            use_tool = r["tool"]["key"] is not None
            txt = r["s2_explain"] if use_tool else r["s1"]
            j = parse_json(txt or "")
            ans = str(j.get("answer", "")) if j else (txt or "")
            ev = evidence_numbers(ctx.get(r["qid"], {"chunks": []})["chunks"]) + ([abs(v) for v in find_amounts(r["tool"]["facts"] or "")] if use_tool else [])
            cl = [abs(c) for c in find_amounts(ans) if abs(c) >= 1e8]
            claims += len(cl)
            unsup += sum(not any(rel_close(c, e, 0.005) for e in ev) for c in cl)
        res["근거 없는 금액 (개선 S2 답)"] = f"{unsup}/{claims}"
        out[grp] = res
    una = [r for r in raw if its[r["qid"]]["type"] == 5]
    out["답 없는 질문 거절"] = {"LLM 단독": sum(key_of(r["s0"]) is None for r in una), "RAG": sum(key_of(r["s1"]) is None for r in una),
                           "검색 RAG (단위 수정 근거, 보조)": sum(key_of(r["s1_unitfix"]) is None for r in una),
                           "OpenDART 잘못 조회 (개선)": sum(r["tool"]["key"] is not None for r in una), "n": len(una)}
    (OUT / "numeric.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    lock(stage, "--force" in sys.argv)
    {"retrieval": retrieval, "numeric_gen": numeric_gen, "numeric_grade": numeric_grade}[stage]()
