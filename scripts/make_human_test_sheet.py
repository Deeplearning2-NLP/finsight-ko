"""G4: blank sheet for the human-written NEW test (written WITHOUT looking at the reports; evidence is found after).
100 rows (professor: aim for ~100): company compare 25 / year compare 25 / single value 20 (>= 10 outside the 6
OpenDART accounts, e.g. notes or business-section figures) / narrative 20 / unanswerable 10, split over 3 writers.
Usage: python scripts/make_human_test_sheet.py -> docs/deliverables/human_test/human_test_sheet.csv"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = [("기업 비교", 25), ("연도 비교", 25), ("단일 수치", 20), ("서술 요약", 20), ("답 없는 질문", 10)]
WRITERS = ["임병건", "백윤우", "박채영"]
rows, n = [], 0
for t, k in PLAN:
    for i in range(k):
        n += 1
        rows.append([n, WRITERS[(n - 1) % 3], t, "", "", "", "", "", "", "", ""])
hdr = ["번호", "작성자", "유형", "질문 (원문을 보기 전에 작성)", "회사 (10개사 중, 비교면 '삼성전자;SK하이닉스')", "사업연도 (2022~2024, 둘이면 '2023;2024')",
       "수치 출처 (6계정 / 확장 / 본문) — 6계정=매출·영업이익·순이익·자산·부채·자본, 확장=재무제표의 다른 계정·직원·배당·임원보수·최대주주, 본문=본문·주석에만 있는 숫자", "정답 (수치는 원 단위 또는 '3조 5,128억원', 서술은 2~3문장, 답 없음은 '확인할 수 없음')",
       "근거 청크 ID (여러 개면 ';', 답 없음은 비움)", "질문을 고쳤나 (원래 질문 → 고친 질문)", "메모"]
out = ROOT / "docs/deliverables/human_test/human_test_sheet.csv"
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(hdr)
    w.writerows(rows)
print("wrote", out, len(rows))
