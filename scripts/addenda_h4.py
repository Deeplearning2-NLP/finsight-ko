"""Report addenda H4 (post-hoc, 12/15): is generation deterministic? Re-runs RAG and RAG + OpenDART on the human test
numeric items with the prompts, contexts, model and decoding of scripts/human_test_eval.py numeric_gen. The 12/6
outputs (numeric_raw.jsonl) are only read. No OpenDART call (cached tables).
Runs: r1 r2 r3 = fresh process, same 80-item batch as 12/6 (main); shuffle = batch order shuffled (seed 1);
single = one question per call. -> outputs/midterm/addenda/h4_<run>.jsonl, then `grade` -> h4.json
These five runs used scripts/numeric_qa_v2.py of commit ccb4b84 (account choice depended on hash order).
fixed = one more run after the 12/15 fix of pick_account (same batch as 12/6), then `grade_fixed` -> h4_fixed.json.
Usage: CUDA_VISIBLE_DEVICES=0 $VLLM_PY scripts/addenda_h4.py gen r1 ; .venv/bin/python scripts/addenda_h4.py grade"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
HT, A = ROOT / "outputs/midterm/human_test", ROOT / "outputs/midterm/addenda"
RUNS = ["r1", "r2", "r3", "shuffle", "single"]


def gen(run):
    import numeric_qa as nq
    import numeric_qa_v2 as v2
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    its = [x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8")) if x["type"] in (1, 2, 3, 5)]
    if run == "shuffle":
        random.Random(1).shuffle(its)
    ctx = {c["qid"]: c for c in map(json.loads, open(HT / "contexts.jsonl", encoding="utf-8"))}
    llm = LLM(nq.MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    def call(ps):
        m = [[{"role": "user", "content": p}] for p in ps]
        outs = [llm.chat([x], sp, use_tqdm=False)[0] for x in m] if run == "single" else llm.chat(m, sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs]
    ch = {x["qid"]: [c[:3000] for c in ctx.get(x["qid"], {"chunks": []})["chunks"]] for x in its}
    s1 = call([nq.prompt_s1(x["question"], ch[x["qid"]]) for x in its])
    plans = call([nq.prompt_plan(x["question"]) for x in its])
    fin = nq.load_fin()
    new = [v2.execute_v2(x["question"], nq.parse_json(p), fin) for x, p in zip(its, plans)]
    need = [i for i, e in enumerate(new) if e[0] is not None]
    ex = dict(zip(need, call([nq.prompt_explain(its[i]["question"], new[i][1], ch[its[i]["qid"]]) for i in need])))
    with open(A / f"h4_{run}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": {"run": run, "vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                                     "sampling": repr(sp)}}) + "\n")
        for i, x in enumerate(its):
            f.write(json.dumps({"qid": x["qid"], "s1": s1[i], "plan": plans[i], "tool": {"key": new[i][0], "facts": new[i][1]},
                                "s2_explain": ex.get(i)}, ensure_ascii=False, default=str) + "\n")


def grade():
    import human_test_numeric_key as h
    from numeric_qa_norm import key_of
    key = h.load_key()
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    D, meta = {"12/6": {r["qid"]: r for r in map(json.loads, open(HT / "numeric_raw.jsonl", encoding="utf-8"))}}, {}
    for run in RUNS:
        L = [json.loads(l) for l in open(A / f"h4_{run}.jsonl", encoding="utf-8")]
        meta[run], D[run] = L[0]["meta"], {r["qid"]: r for r in L[1:]}

    def final(r, c):
        s1 = (key_of(r["s1"]), h.answer_text(r["s1"]), r["s1"])
        if c == "RAG" or r["tool"]["key"] is None:
            return s1
        return (r["tool"]["key"], h.answer_text(r["s2_explain"]), r["s2_explain"])
    out = {"meta": meta, "n": len(key)}
    for c in ("RAG", "RAG + OpenDART"):
        T = {run: {q: final(D[run][q], c)[2] for q in key} for run in D}
        S = {run: {q: h.correct(*final(D[run][q], c)[:2], key[q], q, its[q]["type"]) for q in key} for run in D}
        m = ["r1", "r2", "r3"]
        same = lambda X, rs: [q for q in key if len({X[r][q] for r in rs}) == 1]  # noqa: E731
        out[c] = {"same_text_3": len(same(T, m)), "same_correct_3": len(same(S, m)), "correct": {r: sum(S[r].values()) for r in D},
                  "same_text_vs_r1": {r: len(same(T, ["r1", r])) for r in D if r != "r1"},
                  "same_correct_vs_r1": {r: len(same(S, ["r1", r])) for r in D if r != "r1"},
                  "same_text_all": len(same(T, list(D))), "same_correct_all": len(same(S, list(D))),
                  "changed_correct_items": {q: {r: S[r][q] for r in D} for q in key if len({S[r][q] for r in D}) > 1},
                  "tool_used": {r: sum(D[r][q]["tool"]["key"] is not None for q in key) for r in D}}
    (A / "h4.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


def grade_fixed():
    """RAG + OpenDART after the pick_account fix vs the stored 12/6 run. Post-hoc; the headline stays 38/70."""
    import human_test_numeric_key as h
    import numpy as np
    from eval_corpus_a_diagnostics import cluster_bootstrap
    key = h.load_key()
    per = json.loads((HT / "numeric_key.json").read_text())["items"]
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    old = {r["qid"]: r for r in map(json.loads, open(HT / "numeric_raw.jsonl", encoding="utf-8"))}
    new = {r["qid"]: r for r in map(json.loads, open(A / "h4_fixed.jsonl", encoding="utf-8")) if "qid" in r}
    main = "RAG + OpenDART (12/2 개선, 주 결과)"

    def ok(q, c):
        from numeric_qa_norm import key_of
        r = new[q]
        f = (r["tool"]["key"], h.answer_text(r["s2_explain"])) if c == main and r["tool"]["key"] is not None else (key_of(r["s1"]), h.answer_text(r["s1"]))
        return h.correct(*f, key[q], q, its[q]["type"])
    qs = list(key)
    n, r = np.array([ok(q, main) for q in qs], float), np.array([ok(q, "RAG") for q in qs], float)
    out = {"n": 70, "correct": {"RAG": int(r.sum()), "RAG + OpenDART": int(n.sum())}, "correct_12_6": {"RAG": 8, "RAG + OpenDART": 38},
           "diff": float((n - r).mean()), "ci95": cluster_bootstrap(n - r, np.arange(70), 1000)["ci95"],
           "changed_items": {q: [per[q]["score"][main], bool(v)] for q, v in zip(qs, n) if per[q]["score"][main] != bool(v)},
           "lookup_used": sum(new[q]["tool"]["key"] is not None for q in qs),
           "lookup_changed": {q: [str(old[q]["tool"]["key"]), str(new[q]["tool"]["key"])] for q in qs if old[q]["tool"]["key"] != new[q]["tool"]["key"]},
           "unanswerable_lookup": sum(new[q]["tool"]["key"] is not None for q in new if its[q]["type"] == 5)}
    (A / "h4_fixed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"gen": lambda: gen(sys.argv[2]), "grade": grade, "grade_fixed": grade_fixed}[sys.argv[1]]()
