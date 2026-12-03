"""I7 12/3 fixes after the 30-item cross-check (before the 12/5 lock). Every change is "근거 확인 후 수정" and is written
to the sheet's '질문을 고쳤나' column (question edits: '원래 질문 → 고친 질문'; evidence-only edits: what was added).
  1) item 90 question replaced (original asked about outage prevention / recovery, which the report does not cover:
     evidence3_90.xlsx keyword search); new answer and gold 20230331003960_0015; tagged [원문 확인 후 작성].
  2) wording only (answer and gold unchanged): 6, 7, 50, 87, 92, 95.
  3) cross-check '수정' items: header chunks that show 제N기 = fiscal year and the unit are added to the gold ids
     (8, 14, 28, 29, 43, 54, 58, 67); item 2: the 기아 chunk (2023 report, prior-year column; corpus_a shows a wrong
     '(단위: 원)' header) is replaced by the 기아 2022 report's consolidated income statement 20230309000734_0082.
Each added chunk is checked to contain the expected text, and numeric answers are recomputed from the chunk values.
Usage: .venv/bin/python scripts/i7_fix_1203.py"""
import csv
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "docs/deliverables/human_test/human_test_sheet.csv"
TAG = "근거 확인 후 수정 (12/3)"

Q90 = "두나무의 2022년 사업보고서에 따르면 업비트는 보안과 투자자 보호를 위해 어떤 조치를 하고 있나요?"
A90 = ("ISMS·ISMS-P 인증과 ISO 인증 4종으로 보안 관리체계를 갖추고, 2022년 11월 자체 로그인 시스템을 도입했으며 2022년 12월부터 "
       "버그바운티로 보안 취약점을 점검한다. 투자자 보호를 위해 거래지원 사기·선동 및 선행매매 신고 채널과 보이스피싱 전담 콜센터를 "
       "운영하고, 투자자보호센터에서 디지털 자산 교육, 백서 국문 번역, 전자금융사기 피해자 심리상담을 지원한다.")
QEDIT = {
    6: "HMM과 한국전력공사의 2022년 사업보고서 기준, 2022년 연결 영업이익은 각각 얼마인가요? 손실이면 음수로 표시해 주세요.",
    7: "2022년 사업보고서 기준으로, 2022년 말 한전과 HMM 중 연결 자본총계가 더 큰 쪽은 어디야?",
    50: "HMM의 연결 유형자산 장부금액은 2022년 말 대비 2024년 말에 얼마 변했는가? (2022년 말은 2022년 사업보고서, 2024년 말은 2024년 사업보고서에 공시된 금액 기준)",
    87: "한국전력공사의 2024년 사업보고서는 전기요금이 어떻게 구성되고 어떤 원칙으로 조정된다고 설명하나요?",
    92: "SK하이닉스 2023년 사업보고서에 공시된 정보만으로, 고객사별 HBM 공급계약의 개별 단가를 알 수 있나요?",
    95: "기아 2022년 사업보고서에 공시된 정보만으로, 개별 국내 대리점이 받은 판매 수수료율을 알 수 있나요?",
}
# item: [(chunk to add, regex it must contain, why)]
ADD = {
    8: [("20240814004195_0141", r"제 23 기 2023\.12\.31", "국민은행 연결 재무상태표 머리글(제23기=2023.12.31, 백만원)"),
        ("20240313001451_0128", r"제 56 기 2023\.12\.31", "현대자동차 연결 재무상태표 머리글(제56기=2023.12.31, 백만원)")],
    14: [("20250313001390_0100", r"제 81 기 2024\.01\.01", "기아 연결 현금흐름표 머리글(제81기=2024, 백만원)")],
    28: [("20250311001085_0094", r"제 56 기 2024\.01\.01[\s\S]*영업이익 \(주29\) \| 32,725,961 \| 6,566,976",
          "삼성전자 연결 손익계산서(제56기=2024·제55기=2023, 백만원, 영업이익)")],
    29: [("20250312001148_0127", r"제 57 기 2024\.12\.31", "현대자동차 2024 연결 재무상태표 머리글(제57기=2024.12.31, 백만원)"),
         ("20240313001451_0128", r"제 56 기 2023\.12\.31", "현대자동차 2023 연결 재무상태표 머리글(제56기=2023.12.31, 백만원)")],
    43: [("20250318000828_0064", r"제 49 기 2024\.01\.01", "HMM 2024 보고서 머리글(제49기=2024)"),
         ("20230714000061_0081", r"제 47 기 2022\.01\.01", "HMM 2022 보고서 머리글(제47기=2022)")],
    54: [("20230309000734_0382", r"제79기\(2022년", "기아 배당 섹션의 제79기(2022년) 표기")],
    58: [("20230714000061_0091", r"제 47 기 2022\.01\.01[\s\S]*단위 : 백만원", "HMM 연결 현금흐름표 머리글(제47기=2022, 백만원)")],
    67: [("20250318000747_1043", r"당기 \| \(단위 : 백만원\)", "1045가 속한 주석 표의 '당기·백만원' 머리글"),
         ("20250318000747_0279", r"제 64 기 2024\.01\.01[\s\S]*단위 : 백만원", "한전 연결 손익계산서 머리글(제64기=2024, 백만원)"),
         ("20250318000747_0281", r"금융원가 \| 7,535,228 \| 5,347,018", "연결 손익계산서 금융원가: 제64기 7,535,228 / 제63기 5,347,018 (1045=2024, 1049=2023)")],
}
REPLACE = {2: ("20240312000909_0090", "20230309000734_0082", r"제 79 기 2022\.01\.01[\s\S]*단위 : 백만원[\s\S]*영업이익 \| 7,233,120",
               "기아 2022 보고서 연결 손익계산서(제79기=2022, 백만원, 영업이익 7,233,120)")}
# recomputed numeric answers (값, 단위 백만원) -> must equal the sheet's answer
CHECK = {2: (9_819_769 - 7_233_120, "2,586,649,000,000원"), 28: (32_725_961 - 6_566_976, "26,158,985,000,000원")}


def main():
    text = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id").text
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    col = {k: next(x for x in rows[0] if x.startswith(k)) for k in ("질문 (", "질문을", "정답", "근거", "메모", "수치 출처")}
    idx = {int(r["번호"]): r for r in rows}
    assert "9,819,769" in text["20240314001531_0732"]

    def note(r, s):
        r[col["질문을"]] = s

    def orig_q(r):  # question as written in step 1 (before any edit)
        e = r[col["질문을"]]
        return e.split(" → ")[0].replace(f"{TAG}: ", "") if " → " in e else r[col["질문 ("]]

    shutil.copy(SHEET, SHEET.with_suffix(".before_fix_1203.csv"))
    # 1) item 90
    r = idx[90]
    o = orig_q(r)
    assert all(k in text["20230331003960_0015"] for k in ("ISMS-P", "ISO", "2022년 11월", "버그바운티", "보이스피싱", "투자자보호센터", "백서", "심리상담"))
    r[col["질문 ("]], r[col["정답"]], r[col["근거"]] = Q90, A90, "20230331003960_0015"
    r[col["메모"]] = ("[원문 확인 후 작성] 원래 질문(" + o + ")은 두나무 2022 보고서에 시스템 장애 예방·복구 근거가 없어(장애·재해복구·이중화·백업·비상 "
                    "키워드 검색, evidence3_90.xlsx) 원문을 확인한 뒤 질문과 정답을 새로 썼다. 결과표에서 '원문 확인 후 작성'으로 따로 표시. "
                    + r[col["메모"]]).strip()
    note(r, f"{TAG}: {o} → {Q90}")
    # 2) wording only
    for n, q in QEDIT.items():
        r = idx[n]
        o = orig_q(r)
        r[col["질문 ("]] = q
        note(r, f"{TAG}: {o} → {q}")
    # 3) header chunks / replacement
    for n, adds in ADD.items():
        r = idx[n]
        gold = [g for g in r[col["근거"]].split(";") if g]
        what = []
        for g, pat, why in adds:
            assert re.search(pat, text[g]), (n, g, pat)
            if g not in gold:
                gold.append(g)
                what.append(f"{g}({why})")
        r[col["근거"]] = ";".join(gold)
        note(r, f"{TAG}: 질문·정답 그대로, 근거에 머리글 청크 추가 — " + "; ".join(what))
    for n, (old, new, pat, why) in REPLACE.items():
        r = idx[n]
        assert re.search(pat, text[new]), (n, new)
        gold = [new if g == old else g for g in r[col["근거"]].split(";") if g]
        assert new in gold
        r[col["근거"]] = ";".join(gold)
        note(r, f"{TAG}: 질문·정답 그대로, 근거 {old}(기아 2023 보고서의 전기 열, corpus_a 머리글 단위 '원' 오표기) → {new}({why})")
    for n, (v, s) in CHECK.items():
        assert f"{v:,},000,000원" == s and s in idx[n][col["정답"]], (n, v, idx[n][col["정답"]])
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for n in sorted({90, *QEDIT, *ADD, *REPLACE}):
        print(n, "|", idx[n][col["질문을"]][:160])


if __name__ == "__main__":
    main()
