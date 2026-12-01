"""G3: rule-based filter for M1 training pairs, derived from the team's review reasons (99 pairs, consensus).

Rules (each flags a pair as likely 모호/오류):
  mixed_script   question contains CJK ideographs (Chinese fragments in the generated question)
  no_unit        numeric question, positive chunk has no "(단위" / "단위:" anywhere (amount cannot be fixed)
  generic        both company and fiscal year omitted in the question (answer is not specific to one report)
  total_row      numeric answer sits in a 합계/소계/총계 row but the question does not say 합계/소계/총계
  answer_absent  numeric answer string not found in the positive chunk
Reports per-rule and union precision/recall against the review (bad = 모호 or 오류), and how many of the 4,646
pairs each rule removes. Writes data/train/pairs_m1_filtered.jsonl (union of rules removed).
Usage: python scripts/pair_filter_rules.py -> outputs/midterm/pair_filter_eval.json
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r"[一-鿿]")


def digits(s):
    return re.sub(r"[^\d]", "", s or "")


def rules(p):
    q, pos, ans = p["anchor"], p["positive"], str(p.get("answer") or "")
    sp = p.get("spec") or {}
    out = set()
    if CJK.search(q):
        out.add("mixed_script")
    if p.get("is_numeric") and not re.search(r"단위", pos):
        out.add("no_unit")
    if sp.get("year") == "omitted" and sp.get("company") == "omitted":
        out.add("generic")
    if p.get("is_numeric"):
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?", ans)
        hit_rows = [l for l in pos.split("\n") if nums and any(n in l for n in nums)]
        if hit_rows and all(re.search(r"합\s*계|소\s*계|총\s*계", l.split("|")[1] if l.count("|") > 1 else l) for l in hit_rows) \
                and not re.search(r"합계|소계|총계|전체|총", q):
            out.add("total_row")
        d = digits(ans)
        if d and len(d) >= 2 and d not in digits(pos):
            out.add("answer_absent")
    return out


def main():
    pairs = [json.loads(l) for l in open(ROOT / "data/train/pairs_m1.jsonl", encoding="utf-8")]
    lab = {}
    for r in ("임병건", "백윤우", "박채영"):
        for x in csv.DictReader(open(ROOT / f"docs/deliverables/review_pairs_{r}.csv", encoding="utf-8-sig")):
            lab[x["pair_id"]] = x["판정(답가능/베끼기/모호/오류)"].strip()
    flags = {p["pair_id"]: rules(p) for p in pairs}
    names = ["mixed_script", "no_unit", "generic", "total_row", "answer_absent"]
    rev = [pid for pid in lab]
    bad = {pid for pid in rev if lab[pid] in ("모호", "오류")}
    res = {}
    for n in names + ["union"]:
        f = {pid for pid in rev if (flags[pid] if n == "union" else ({n} & flags[pid]))}
        tp = len(f & bad)
        res[n] = {"flagged_in_review": len(f), "true_bad": tp, "precision": tp / len(f) if f else None,
                  "recall": tp / len(bad), "removed_of_4646": sum(1 for v in flags.values() if (v if n == "union" else n in v))}
    keep = [p for p in pairs if not flags[p["pair_id"]]]
    with open(ROOT / "data/train/pairs_m1_filtered.jsonl", "w", encoding="utf-8") as f:
        for p in keep:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    out = {"n_pairs": len(pairs), "n_kept": len(keep), "review_n": len(rev), "review_bad": len(bad), "rules": res,
           "kept_review_labels": {l: sum(1 for pid in rev if not flags[pid] and lab[pid] == l) for l in ("답가능", "베끼기", "모호", "오류")}}
    (ROOT / "outputs/midterm/pair_filter_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
