"""G4: evidence finder for human-written questions. Shows the top-k chunks by Kiwi BM25 within the company / fiscal
year given (or extracted from the question). Only BM25 is used, so the systems under test do not shape the labels.
Usage: python scripts/find_evidence.py "질문" [--corp 기아] [--year 2024] [-k 20] [--grep 영업이익]"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finsight.query_meta import extract  # noqa: E402
from finsight.tokenize import TOKENIZERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--corp", nargs="*")
    ap.add_argument("--year", nargs="*", type=int)
    ap.add_argument("-k", type=int, default=20)
    ap.add_argument("--grep", help="only chunks containing this regex")
    a = ap.parse_args()
    c = pd.read_json(ROOT / "data/processed/corpus_a_unitfix_AB.jsonl", lines=True, dtype={"chunk_id": str})
    m = extract(a.question)
    corps = a.corp or m["companies"]
    years = a.year or m["fiscal_years"]
    sel = c
    if corps:
        sel = sel[sel.corp_name.isin(corps)]
    if years:
        sel = sel[sel.fiscal_year.isin(years)]
    if a.grep:
        sel = sel[sel.text.str.contains(a.grep, regex=True)]
    if sel.empty:
        print("no chunk under this filter")
        return
    from rank_bm25 import BM25Okapi
    tok = TOKENIZERS["kiwi_content"]
    bm = BM25Okapi([tok(t) for t in sel.text])
    s = bm.get_scores(tok(a.question))
    print(f"filter: companies={corps} years={years} chunks={len(sel)}\n")
    for i in np.argsort(-s)[: a.k]:
        r = sel.iloc[i]
        print(f"[{r.chunk_id}] {r.corp_name} FY{r.fiscal_year} · {r.section_path}  (BM25 {s[i]:.1f})")
        print("   " + re.sub(r"\s+", " ", r.text)[:300] + "\n")


if __name__ == "__main__":
    main()
