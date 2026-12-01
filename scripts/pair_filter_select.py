"""G3: build the training-pair variants compared on dev (rules fixed in docs/decisions.md 2026-12-01).
  f_rule   : remove pairs flagged by scripts/pair_filter_rules.py
  f_judge  : remove pairs flagged by the rules OR labelled 모호/오류 by the EXAONE judge (pair_judge.py)
  r_rule / r_judge : random subsets (seed 42) of the full 4,646 with the same size as f_rule / f_judge (controls for
             "less data"). Judge agreement with the 99 consensus-reviewed pairs is reported.
Usage: python scripts/pair_filter_select.py -> data/train/pairs_m1_{f_rule,f_judge,r_rule,r_judge}.jsonl,
       outputs/midterm/pair_filter_select.json"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pair_filter_rules import rules  # noqa: E402


def main():
    pairs = [json.loads(l) for l in open(ROOT / "data/train/pairs_m1.jsonl", encoding="utf-8")]
    jf = ROOT / "outputs/midterm/pair_judge.jsonl"
    judge = {j["pair_id"]: j["label"] for j in map(json.loads, open(jf, encoding="utf-8"))} if jf.exists() else {}
    lab = {}
    for r in ("임병건", "백윤우", "박채영"):
        for x in csv.DictReader(open(ROOT / f"docs/deliverables/review_pairs_{r}.csv", encoding="utf-8-sig")):
            lab[x["pair_id"]] = x["판정(답가능/베끼기/모호/오류)"].strip()
    rule_bad = {p["pair_id"] for p in pairs if rules(p)}
    judge_bad = {pid for pid, l in judge.items() if l in ("모호", "오류")}
    bad = {pid for pid, l in lab.items() if l in ("모호", "오류")}

    def pr(flagged):
        f = flagged & set(lab)
        tp = len(f & bad)
        return {"flagged": len(f), "precision": round(tp / len(f), 3) if f else None, "recall": round(tp / len(bad), 3)}
    agree3 = (sum((judge[pid] == lab[pid]) or (judge[pid] == "답가능" and lab[pid] == "베끼기") for pid in lab) / len(lab)) if judge else None
    variants = {"f_rule": [p for p in pairs if p["pair_id"] not in rule_bad]}
    if judge:
        variants["f_judge"] = [p for p in pairs if p["pair_id"] not in rule_bad | judge_bad]
    rng = random.Random(42)
    for k in ("rule", "judge"):  # r_rule is drawn first, so it is the same with or without the judge file
        if f"f_{k}" in variants:
            variants[f"r_{k}"] = rng.sample(pairs, len(variants[f"f_{k}"]))
    for k, v in variants.items():
        with open(ROOT / f"data/train/pairs_m1_{k}.jsonl", "w", encoding="utf-8") as f:
            for p in v:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    kept = {k: sum(1 for p in v if p["pair_id"] in bad) / max(1, sum(1 for p in v if p["pair_id"] in lab))
            for k, v in variants.items()}
    out = {"sizes": {k: len(v) for k, v in variants.items()}, "judge_label_counts": {l: sum(1 for x in judge.values() if x == l) for l in ("답가능", "모호", "오류")},
           "vs_review": {"rules": pr(rule_bad), "judge": pr(judge_bad), "rules_or_judge": pr(rule_bad | judge_bad),
                         "judge_3way_agreement": round(agree3, 3) if agree3 is not None else None},
           "bad_share_among_reviewed_kept": {k: round(v, 3) for k, v in kept.items()}, "bad_share_all_reviewed": round(len(bad) / len(lab), 3)}
    (ROOT / "outputs/midterm/pair_filter_select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
