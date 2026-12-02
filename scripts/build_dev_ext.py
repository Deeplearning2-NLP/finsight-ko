"""I2: 20 dev-only numeric items whose answers are OUTSIDE the 6 OpenDART accounts (written by Claude for dev checks;
NOT part of any test, NOT used in the human test). Three groups (same as the human-test report):
  계정 확장-재무제표 : other accounts of the consolidated statements (fnlttSinglAcntAll)
  계정 확장-주요정보 : 정기보고서 주요정보 API (직원, 배당, 이사·감사 보수)
  API 밖            : numbers only in the report body / notes (subscribers, unit sales, LCR, subsidiaries ...)
Answers are the report's own figures; gold chunks are the corpus_a chunks of that company-year containing the figure
(the API-밖 items name their chunk, checked to contain the figure).
Usage: python scripts/build_dev_ext.py -> data/eval/dev_ext20.jsonl"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# (group, question, corp, year, value, unit, figure strings to find, fixed gold chunk or None)
ITEMS = [
    ("계정 확장-재무제표", "삼성전자의 2024 사업연도 연결 영업활동현금흐름은 얼마인가?", "삼성전자", 2024, 72982621e6, "원", ["72,982,621"], None),
    ("계정 확장-재무제표", "SK하이닉스의 2023 사업연도 연결 판매비와관리비는 얼마였나?", "SK하이닉스", 2023, 7196865e6, "원", ["7,196,865"], None),
    ("계정 확장-재무제표", "현대자동차의 2022 사업연도 말 연결 현금및현금성자산은 얼마인가?", "현대자동차", 2022, 20864879e6, "원", ["20,864,879"], None),
    ("계정 확장-재무제표", "LG전자의 2024 사업연도 말 연결 유동자산은 얼마인가?", "LG전자", 2024, 33923517e6, "원", ["33,923,517"], None),
    ("계정 확장-재무제표", "기아의 2023 사업연도 연결 매출원가는 얼마였나?", "기아", 2023, 77179573e6, "원", ["77,179,573"], None),
    ("계정 확장-재무제표", "HMM의 2024 사업연도 말 연결 이익잉여금은 얼마인가?", "HMM", 2024, 14114764e6, "원", ["14,114,764"], None),
    ("계정 확장-주요정보", "기아의 2024 사업연도 말 직원 수는 모두 몇 명인가?", "기아", 2024, 35747, "명", ["35,747"], None),
    ("계정 확장-주요정보", "현대자동차의 2023 사업연도 보통주 1주당 현금배당금은 얼마인가?", "현대자동차", 2023, 11400, "원", ["11,400"], None),
    ("계정 확장-주요정보", "현대자동차의 2023 사업연도 연결 현금배당성향은 몇 %인가?", "현대자동차", 2023, 25.10, "%", ["25.10", "25.1"], None),
    ("계정 확장-주요정보", "SK하이닉스의 2024 사업연도 이사·감사 전체 보수총액은 얼마인가?", "SK하이닉스", 2024, 4346e6, "원", ["4,346"], None),
    ("계정 확장-주요정보", "현대자동차의 2023 사업연도 현금배당금 총액은 얼마인가?", "현대자동차", 2023, 2998657e6, "원", ["2,998,657"], None),
    ("계정 확장-주요정보", "기아의 2024 사업연도 남성 직원 1인 평균 급여액은 얼마인가?", "기아", 2024, 137e6, "원", ["137,000,000", "137,000", "137"], None),
    ("API 밖", "SK텔레콤의 2022 사업연도 말 5G 가입자는 몇 명인가?", "SK텔레콤", 2022, 13390000, "명", ["1,339만"], "20230320000235_0033"),
    ("API 밖", "삼성전자의 2022 사업연도 사업보고서에 나온 종속기업 수는 몇 개인가?", "삼성전자", 2022, 232, "개", ["232개"], "20230307000542_0035"),
    ("API 밖", "삼성전자의 2024 사업연도 사업보고서에 나온 종속기업 수는 몇 개인가?", "삼성전자", 2024, 228, "개", ["228개"], "20250311001085_0033"),
    ("API 밖", "기아 쏘렌토의 2024년 국내 판매 대수는 몇 대인가?", "기아", 2024, 94538, "대", ["94,538"], "20250313001390_0044"),
    ("API 밖", "국민은행의 2023년 4분기 유동성커버리지비율(LCR)은 몇 %인가?", "국민은행", 2023, 102.90, "%", ["102.90"], "20240814004195_1169"),
    ("API 밖", "SK텔레콤 사업보고서에 나온 SK브로드밴드의 2024년 연결 매출액은 얼마인가?", "SK텔레콤", 2024, 4.4089e12, "원", ["4조 4,089억"], "20250317000684_0041"),
    ("API 밖", "기아의 2024년 연결 기준 ASP(평균판매가격)는 얼마인가?", "기아", 2024, 36.5e6, "원", ["3,650만원"], "20250313001390_0509"),
    ("API 밖", "현대자동차의 2024 사업연도 차량부문 매출액은 얼마인가?", "현대자동차", 2024, 136725011e6, "원", ["136,725,011"], "20250312001148_0049"),
]


def main():
    c = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    ci = c.set_index("chunk_id")
    out, report = [], []
    for k, (grp, q, corp, y, v, unit, figs, fixed) in enumerate(ITEMS, 1):
        if fixed:
            assert any(f in ci.loc[fixed, "text"] for f in figs), (fixed, figs)
            gold = [fixed]
        else:
            g = c[(c.corp_name == corp) & (c.fiscal_year == y)]
            hit = g[g.text.apply(lambda t: any(re.search(r"(?<![\d,])" + re.escape(f) + r"(?![\d])", t) for f in figs))]
            gold = hit.chunk_id.tolist()[:8]
        report.append((k, grp, len(gold)))
        out.append({"qid": f"devext-{k:02d}", "type": 1, "question": q, "corp": [corp], "fiscal_year": [y],
                    "answer_value": float(v), "answer_alt": None, "answer_unit": unit, "group": grp,
                    "in_6_accounts": False, "gold_chunk_ids": gold, "split": "dev_ext", "origin": "dev-ext (Claude, dev only)",
                    "generated_by": "claude-dev-ext", "notes": "dev only; never in a test"})
    with open(ROOT / "data/eval/dev_ext20.jsonl", "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
