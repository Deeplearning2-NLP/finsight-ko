"""Assert zero overlap between training and evaluation, using only the files in splits/ (12/8).
Usage: .venv/bin/python scripts/check_splits.py"""
import json
from pathlib import Path

import pandas as pd

S = Path(__file__).resolve().parents[1] / "splits"
J = lambda n: json.loads((S / n).read_text(encoding="utf-8"))  # noqa: E731


def main():
    c = J("companies.json")
    p = pd.read_json(S / "train_pairs_m1_ids.jsonl", lines=True, dtype=str)
    assert not set(c["train_companies"]) & set(c["eval_companies"]), "company in both train and eval"
    assert not set(p.corp_name) & set(c["eval_companies"]), "evaluation company in training pairs"
    assert not {f["rcept_no"] for f in c["train_filings"]} & {f["rcept_no"] for f in c["eval_filings"]}, "filing in both"
    train_chunks = set(p.positive_id) | set(p.neg_year_id.dropna()) | set(p.neg_section_id.dropna()) | set(p.neg_easy_id.dropna())
    train_chunks.discard("None")
    eval_rcept = {f["rcept_no"] for f in c["eval_filings"]}
    assert not {x.split("_")[0] for x in train_chunks} & eval_rcept, "training chunk from an evaluation filing"
    gold = set()
    for v in ("evalset_v1_ids.json", "evalset_v1_1_ids.json"):
        e = J(v)
        assert not {x["qid"] for x in e["dev"]} & {x["qid"] for x in e["test"]}, f"{v}: dev/test overlap"
        gold |= {g for s in ("dev", "test") for x in e[s] for g in x["gold_chunk_ids"]}
    h = J("human_test_ids.json")
    assert len(h) == 100 and len({x["qid"] for x in h}) == 100
    gold |= {g for x in h for g in x["gold_chunk_ids"]}
    f = J("findartbench_ids.json")
    gold |= {g for v in f["ctx_gold_chunk_ids"].values() for g in v}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        for k in ("question_ids", "ctx_ids", "doc_ids"):
            assert not set(map(str, f[a][k])) & set(map(str, f[b][k])), f"FinDartBench {a}/{b} {k} overlap"
    assert set(f["test_mapped_question_ids"]) <= set(map(str, f["test"]["question_ids"])) and len(f["test_mapped_question_ids"]) == 1947
    assert not train_chunks & gold, "training chunk is a gold chunk of an evaluation set"
    sub = J("train_pairs_g3_subsets.json")
    assert all(set(v) <= set(p.pair_id) for v in sub.values()), "filter subset not inside the M1 pairs"
    print(f"overlap 0: {len(c['train_companies'])} train / {len(c['eval_companies'])} eval companies, {len(p)} pairs, "
          f"{len(train_chunks)} training chunks vs {len(gold)} gold chunks, FinDartBench train/dev/test disjoint")


if __name__ == "__main__":
    main()
