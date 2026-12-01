"""FinDartBench dev BM25 baselines (whitespace / Kiwi content words) on corpus_a, for the final results table
(test values come from the proposal run). Usage: python scripts/fdb_dev_bm25.py -> outputs/midterm/fdb_dev_bm25.json"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import eval_v2  # noqa: E402
from eval_corpus_a_diagnostics import metrics  # noqa: E402
from finsight.tokenize import TOKENIZERS  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

env = eval_v2.Env("fdb", "dev")
out = {"n": len(env.q)}
toks = pickle.load(open(eval_v2.C / "corpus_kiwi_content.pkl", "rb")) if (eval_v2.C / "corpus_kiwi_content.pkl").exists() else \
    [TOKENIZERS["kiwi_content"](t) for t in env.texts]
for name, tk, ct in (("BM25 공백", TOKENIZERS["whitespace"], [TOKENIZERS["whitespace"](t) for t in env.texts]), ("BM25 Kiwi 내용어", TOKENIZERS["kiwi_content"], toks)):
    bm = BM25Okapi(ct)
    rk = [env.topk(bm.get_scores(tk(q)).astype(np.float32), None, 10) for q in env.q]
    out[name] = metrics(rk, env.gold)
    print(name, {k: round(v, 3) for k, v in out[name].items()})
(eval_v2.M / "fdb_dev_bm25.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
