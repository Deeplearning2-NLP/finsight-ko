"""I6: training-pair review over both rounds (round 1: 99 pairs, 3-person consensus; round 2: 101 pairs, independent
with 15 double-judged -> kappa). Usable = 답가능 + 베끼기. Round-2 overlap pairs count once (label of the owner).
Usage: python scripts/tally_pairs_200.py -> docs/deliverables/review_round2/review_tally_200.md"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tally_human_review import PAIR_LABELS, fmt_rate, kappa, norm  # noqa: E402


def labels(d):
    key = json.loads((d / "review_key_pairs.json").read_text())
    lab = {}
    for r in key["own"]:
        f = d / f"review_pairs_{r}.csv"
        if f.exists():
            for row in csv.DictReader(open(f, encoding="utf-8-sig")):
                lab[(r, row["pair_id"])] = norm(row["판정(답가능/베끼기/모호/오류)"], PAIR_LABELS)
    final = {p: lab.get((r, p)) for r, ps in key["own"].items() for p in ps}
    owner = {p: r for r, ps in key["own"].items() for p in ps}
    a = [lab.get((owner[p], p)) for r, ps in key["overlap"].items() for p in ps]
    b = [lab.get((r, p)) for r, ps in key["overlap"].items() for p in ps]
    return final, (a, b)


r1, _ = labels(ROOT / "docs/deliverables")
r2, (a, b) = labels(ROOT / "docs/deliverables/review_round2")
assert not set(r1) & set(r2)
L = ["# 학습 쌍 사람 검수 200쌍 집계 (1차 99쌍 합의 + 2차 101쌍 독립)", ""]
for name, lab in (("1차 (3인 합의)", r1), ("2차 (독립)", r2), ("합계 200쌍", {**r1, **r2})):
    j = {p: v for p, v in lab.items() if v}
    n = len(j)
    use = sum(v in ("답가능", "베끼기") for v in j.values())
    err = sum(v == "오류" for v in j.values())
    amb = sum(v == "모호" for v in j.values())
    L.append(f"- **{name}**: 판정 {n}/{len(lab)} · 사용 가능 {fmt_rate(use, n)} · 모호 {fmt_rate(amb, n)} · 오류 {fmt_rate(err, n)}")
k, po, m = kappa(a, b, PAIR_LABELS)
L += ["", f"- 2차 겹친 15쌍 독립 일치도: " + (f"Cohen's κ = {k:.2f}, p_o = {po:.1%} (n = {m})" if m else "아직 없음")]
out = ROOT / "docs/deliverables/review_round2/review_tally_200.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
