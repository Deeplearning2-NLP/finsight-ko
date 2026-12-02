"""I6: second training-pair review round (professor asked for ~200 reviewed pairs).
101 pairs of the 200-pair list (outputs/midterm/pairs_m1_review_200.md) NOT in round 1 (docs/deliverables/
review_key_pairs.json), seed 43, split 34/34/33 over 임병건/백윤우/박채영. 15 pairs are judged twice, independently
(each sheet also gets 5 pairs from the next reviewer's share, A<-B, B<-C, C<-A, shuffled in) -> Cohen's kappa.
Same columns and labels as round 1. Tally: python scripts/tally_human_review.py --dir docs/deliverables/review_round2
(kappa ON), then python scripts/tally_pairs_200.py for both rounds together.
Usage: python scripts/make_review_sheets_round2.py -> docs/deliverables/review_round2/review_pairs_<name>.csv"""
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_review_sheets import PAIR_REVIEWERS, SPEC_KO, write  # noqa: E402

OUT = ROOT / "docs/deliverables/review_round2"
ids = re.findall(r"^## \d+\. `(m1-\d{5})`", (ROOT / "outputs/midterm/pairs_m1_review_200.md").read_text(), re.M)
r1 = json.loads((ROOT / "docs/deliverables/review_key_pairs.json").read_text())
done = {p for v in r1["own"].values() for p in v}
rest = [p for p in ids if p not in done]
assert len(rest) == 101, len(rest)
pick = random.Random(43).sample(rest, 101)
sizes = [34, 34, 33]
own, k = {}, 0
for r, n in zip(PAIR_REVIEWERS, sizes):
    own[r] = pick[k:k + n]
    k += n
extra = {r: own[PAIR_REVIEWERS[(i + 1) % 3]][:5] for i, r in enumerate(PAIR_REVIEWERS)}
pairs = {p["pair_id"]: p for p in map(json.loads, open(ROOT / "data/train/pairs_m1.jsonl", encoding="utf-8"))}
header = ["번호", "pair_id", "회사", "사업연도", "섹션", "질문 형식", "질문", "생성 모델 답", "정답 청크(본문)",
          "판정(답가능/베끼기/모호/오류)", "이유(한 줄)"]
OUT.mkdir(parents=True, exist_ok=True)
for r in PAIR_REVIEWERS:
    items = own[r] + extra[r]
    random.Random(f"43-{r}").shuffle(items)
    rows = []
    for n, pid in enumerate(items, 1):
        p = pairs[pid]
        sp = p.get("spec") or {}
        fmt = " / ".join(x for x in (SPEC_KO.get(sp.get("year"), sp.get("year")), SPEC_KO.get(sp.get("company"), sp.get("company")),
                                      "숫자 질문" if p.get("is_numeric") else "서술 질문") if x)
        rows.append([n, pid, p["corp_name"], p["fiscal_year"], p["section_path"], fmt, p["anchor"], p.get("answer") or "",
                     p["positive"], "", ""])
    write(OUT / f"review_pairs_{r}.csv", header, rows)
(OUT / "review_key_pairs.json").write_text(json.dumps({"seed": 43, "own": own, "overlap": extra,
    "overlap_rule": "each sheet = own share + first 5 of the next reviewer's share (A<-B, B<-C, C<-A); judge independently"},
    ensure_ascii=False, indent=1))
assert not set(pick) & done and len(set(pick)) == 101
print("round 2:", {r: len(v) + len(extra[r]) for r, v in own.items()})
