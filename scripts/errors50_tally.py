"""results.md §13 error-50 tally (12/8, post-hoc): counts of the team's per-item classes in
docs/deliverables/human_test/errors50.xlsx. Section = the fine-tuned KURE + RRF + filter top-1 chunk.
Usage: .venv/bin/python scripts/errors50_tally.py"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GENERAL = r"임원 및 직원 등의 현황|주주에 관한 사항|회사의 연혁|임원의 보수|회사의 개요 > 1\. 회사의 개요"
SEPARATE = r"> 5\. 재무제표 주석|> 4\. 재무제표$"   # 별도 재무제표 / 주석


def main():
    x = pd.read_excel(ROOT / "docs/deliverables/human_test/errors50.xlsx", sheet_name="오류")
    sec = x["미세조정 KURE + RRF + 필터 · 회사·연도·섹션"].str.split(" · ").str[2]
    s, o = x["분류"] == "섹션 혼동", x["분류"] == "기타"
    cmp_ = x["유형"].isin(["기업 비교", "연도 비교"])
    out = {"n": len(x), "classes": x["분류"].value_counts().to_dict(),
           "section_general_top1": int((s & sec.str.contains(GENERAL)).sum()),
           "section_consolidated_vs_separate": int((s & sec.str.contains(SEPARATE)).sum()),
           "other_comparison": int((o & cmp_).sum()), "other_single_or_narrative": int((o & ~cmp_).sum()),
           "by_classifier": x["분류자"].value_counts().to_dict()}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
