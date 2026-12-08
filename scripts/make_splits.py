"""Reproduction package: write split / ID files to splits/ (IDs and metadata only, 12/8).

FinDartBench text is CC BY-NC and may not be redistributed, so only question / context / doc IDs go in. Training pairs:
pair id + company / year / section + chunk ids (no question or chunk text). The human test file is ours and is copied
whole. Check with:  .venv/bin/python scripts/check_splits.py   (asserts zero train/eval overlap)
Usage: .venv/bin/python scripts/make_splits.py"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_corpus import COMPANIES, YEARS  # noqa: E402

S = ROOT / "splits"


def dump(name, obj):
    (S / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main():
    S.mkdir(exist_ok=True)
    tr = pd.read_csv(ROOT / "data/processed/filings_train.csv", dtype=str)
    ev = pd.read_csv(ROOT / "data/processed/filings_a.csv", dtype=str)
    dump("companies.json", {
        "eval_companies": COMPANIES, "eval_fiscal_years": YEARS,
        "eval_filings": ev[["corp_name", "fiscal_year", "rcept_no", "report_nm"]].to_dict("records"),
        "train_companies": sorted(tr.corp_name.unique()),
        "train_filings": tr[["corp_name", "fiscal_year", "rcept_no", "report_nm"]].to_dict("records")})
    # own eval set v1 / v1.1 (LLM-generated; questions are ours but ids + metadata are enough to rebuild from data/)
    for v, f in (("v1", "evalset_v1.jsonl"), ("v1_1", "evalset_v1_1.jsonl")):
        its = [json.loads(l) for l in open(ROOT / "data/eval" / f, encoding="utf-8")]
        dump(f"evalset_{v}_ids.json", {s: [{"qid": x["qid"], "type": x["type"], "corp": x["corp"], "fiscal_year": x["fiscal_year"],
                                            "gold_chunk_ids": x["gold_chunk_ids"]} for x in its if x.get("split") == s]
                                       for s in ("dev", "test")} | {"excluded_no_split": [x["qid"] for x in its if x.get("split") not in ("dev", "test")]})
    r = json.loads((ROOT / "outputs/midterm/rankings_evalset_v1_test.json").read_text())
    dump("evalset_v1_test_retrieval134_qids.json", r["qids"])
    # FinDartBench: ids only
    sp = json.loads((ROOT / "outputs/proposal/splits.json").read_text())
    mapping = json.loads((ROOT / "outputs/proposal/corpus_a_mapping.json").read_text())["contexts"]
    rt = json.loads((ROOT / "outputs/midterm/rankings_test_final.json").read_text())
    dump("findartbench_ids.json", {
        "note": "FinDartBench (CC BY-NC 4.0) question / context ids only, no text. Split unit = doc_id-context group, seed 42. "
                "'mapped' = contexts mapped to corpus_a chunks (the retrieval evaluation set); test mapped = 1,947 questions.",
        "seed": sp["seed"], "unit": sp["unit"],
        **{s: {k: sp[s][k] for k in ("question_ids", "ctx_ids", "doc_ids")} for s in ("train", "dev", "test")},
        "ctx_gold_chunk_ids": {c: m["gold"] for c, m in mapping.items() if m["mapped"]},
        "test_mapped_question_ids": [str(q) for q in rt["qids"]]})
    # human test: our own file, copied whole + ids
    shutil.copy(ROOT / "data/eval/human_test_v1.jsonl", S / "human_test_v1.jsonl")
    hs = [json.loads(l) for l in open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8")]
    dump("human_test_ids.json", [{"qid": x["qid"], "type": x["type"], "num_group": x.get("num_group"), "corp": x["corp"],
                                   "fiscal_year": x["fiscal_year"], "gold_chunk_ids": x["gold_chunk_ids"]} for x in hs])
    # training pairs (M1, 4,646 = the pairs of every fine-tuned checkpoint) and filter subsets (G3)
    cols = ["pair_id", "corp_name", "fiscal_year", "section_path", "is_numeric", "positive_id", "neg_year_id", "neg_section_id", "neg_easy_id"]
    p = pd.read_json(ROOT / "data/train/pairs_m1.jsonl", lines=True, dtype={c: str for c in cols})
    p[cols].to_json(S / "train_pairs_m1_ids.jsonl", orient="records", lines=True, force_ascii=False)
    sub = {}
    for v in ("f_rule", "f_judge", "r_rule", "r_judge"):
        f = ROOT / f"data/train/pairs_m1_{v}.jsonl"
        if f.exists():
            sub[v] = pd.read_json(f, lines=True, dtype={"pair_id": str}).pair_id.tolist()
    dump("train_pairs_g3_subsets.json", sub)
    print(sorted(x.name for x in S.iterdir()))


if __name__ == "__main__":
    main()
