"""results.md §5 limit (12/3 numbers, script added 12/8 for the reproduction package): among the self-test RAG wrong
answers, how many had chunks whose text differs between corpus_a.jsonl and the unit-fixed corpus_a_unitfix_AB.jsonl
("(단위: 원)" wrongly carried onto continued table chunks). Reads stored outputs only (qa_rows_test.jsonl from the
first numeric test run, qa_contexts_v1.jsonl); no generation.
Usage: .venv/bin/python scripts/unit_mislabel_count.py"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    a = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id").text
    b = pd.read_json(ROOT / "data/processed/corpus_a_unitfix_AB.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id").text
    changed = {c for c in a.index if c in b.index and a[c] != b[c]}
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8"))}
    ctx = {c["qid"]: c["chunk_ids"] for c in map(json.loads, open(ROOT / "data/eval/qa_contexts_v1.jsonl", encoding="utf-8"))}
    rows = [r for r in map(json.loads, open(ROOT / "outputs/midterm/qa_rows_test.jsonl", encoding="utf-8")) if r["type"] != 5]
    wrong = [r for r in rows if not r["s1_correct"]]
    g = lambda r: set(its[r["qid"]]["gold_chunk_ids"])  # noqa: E731
    top = lambda r: set(ctx[r["qid"]])  # noqa: E731
    n = len(wrong)
    out = {"changed_chunks": len(changed), "rag_wrong": n,
           "gold_in_top5_and_changed": sum(bool(g(r) & top(r) & changed) for r in wrong),
           "gold_changed": sum(bool(g(r) & changed) for r in wrong),
           "any_top5_changed": sum(bool(top(r) & changed) for r in wrong)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
