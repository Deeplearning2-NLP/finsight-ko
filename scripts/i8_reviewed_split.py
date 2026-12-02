"""I8: in-house test (first use, saved rankings) split by review status — nothing is re-run.
(a) items in the 30-item 3-person review, (b) the rest; (b) split by whether the v1.1 automatic scan flagged them
(truncated answer, answerless question without report/year, company-compare gold order, numeric gold chunk with a
wrong/missing unit). Fine-tuned minus public KURE R@5 per group (dense and RRF + filter), item bootstrap 95% CI.
Usage: python scripts/i8_reviewed_split.py -> outputs/midterm/i8_reviewed_split.json"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_corpus_a_diagnostics import cluster_bootstrap  # noqa: E402

M = ROOT / "outputs/midterm"
items = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8"))}
R = json.loads((M / "rankings_evalset_v1_test.json").read_text())
qids = R["qids"]
gold = [set(items[q]["gold_chunk_ids"]) for q in qids]
reviewed = set(json.loads((ROOT / "docs/deliverables/review_key_eval.json").read_text())["qids"])
scan_txt = (ROOT / "docs/evalset_v1_1_changes.md").read_text().split("## 나머지 167문항")[1]
flag_kinds = {}
for line in scan_txt.split("\n"):
    m = re.match(r"- \*\*(.+?):\*\* \d+문항(?: — (.*))?", line)
    if m and m.group(2):
        for q in m.group(2).split(", "):
            flag_kinds.setdefault(q.strip(), []).append(m.group(1))
grp = {"(a) 3인 검수 30문항에 포함": [i for i, q in enumerate(qids) if q in reviewed],
       "(b) 검수하지 않은 문항 전체": [i for i, q in enumerate(qids) if q not in reviewed],
       "(b1) 미검수 · 자동 점검에 걸림": [i for i, q in enumerate(qids) if q not in reviewed and q in flag_kinds],
       "(b2) 미검수 · 자동 점검에 안 걸림": [i for i, q in enumerate(qids) if q not in reviewed and q not in flag_kinds],
       "전체 134": list(range(len(qids)))}


def hit(rk, ii):
    return np.array([bool(set(rk[i][:5]) & gold[i]) for i in ii], float)


out = {}
for cfg in ("dense", "RRF+filter"):
    a, b = R["rankings"][f"KURE-v1 공개 | {cfg}"], R["rankings"][f"M3 hard (dev 선택) | {cfg}"]
    for g, ii in grp.items():
        if not ii:
            continue
        ha, hb = hit(a, ii), hit(b, ii)
        d = hb - ha
        ci = cluster_bootstrap(d, np.arange(len(ii)))["ci95"] if len(ii) > 1 else [float("nan")] * 2
        out[f"{cfg} | {g}"] = {"n": len(ii), "public_R@5": float(ha.mean()), "finetuned_R@5": float(hb.mean()),
                              "diff": float(d.mean()), "ci95": ci}
out["flag_kind_counts_in_test"] = {k: sum(1 for i in grp["(b1) 미검수 · 자동 점검에 걸림"] if k in flag_kinds[qids[i]])
                                   for k in sorted({k for v in flag_kinds.values() for k in v})}
(M / "i8_reviewed_split.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for k, v in out.items():
    if isinstance(v, dict) and "diff" in v:
        print(f"{k:45s} n={v['n']:3d} 공개 {v['public_R@5']:.3f} 미세조정 {v['finetuned_R@5']:.3f} 차이 {v['diff']*100:+.1f} [{v['ci95'][0]*100:+.1f}, {v['ci95'][1]*100:+.1f}]")
print(out["flag_kind_counts_in_test"])
