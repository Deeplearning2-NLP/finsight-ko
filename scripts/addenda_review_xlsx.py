"""Team review sheet for the post-hoc H3 / H5-4 judgements (AI-assisted first pass). -> docs/deliverables/review_h3_h5.xlsx
Usage: .venv/bin/python scripts/addenda_review_xlsx.py"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import human_test_numeric_key as h  # noqa: E402

A = ROOT / "outputs/midterm/addenda"
HEAD = ["문항 ID", "질문", "정답", "모델 답", "현재 분류", "근거 한 줄", "검수자 판정", "메모"]
WID = [11, 40, 36, 60, 16, 50, 14, 30]
YEL = PatternFill("solid", fgColor="FFF2CC")


def sheet(wb, title, rows, note):
    ws = wb.create_sheet(title)
    ws.append([note])
    ws.append(HEAD)
    for c in ws[2]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append(r + ["", ""])
    for i, wd in enumerate(WID):
        ws.column_dimensions[chr(65 + i)].width = wd
    for row in ws.iter_rows(min_row=3):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        row[6].fill = row[7].fill = YEL
    ws.freeze_panes = "B3"


def main():
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    raw = {r["qid"]: r for r in map(json.loads, open(ROOT / "outputs/midterm/human_test/numeric_raw.jsonl", encoding="utf-8"))}
    h3 = json.loads((A / "h3.json").read_text())
    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, "H3 RAG 오답 20건", [[r["qid"], r["question"], r["answer"], h.answer_text(raw[r["qid"]]["s1"]), r["label"], r["evidence"]]
                                for r in h3["rows"]],
          "H3: 정답 청크가 RAG top-5에 있는데 RAG가 틀린 43문항 중 seed 42로 뽑은 20건. 분류 = AI 보조 1차 분류(① 행 ② 열 ③ 연결/별도 ④ 단위 ⑤ 계산 ⑥ 답 거부 ⑦ 기타). "
          "모델 답 = RAG(EXAONE) 답 문장. 노란 칸에 '동의' 또는 바꿀 분류와 이유를 적는다.")
    gc = json.loads((A / "grading_check.json").read_text())
    why = {"001": "조회 차이와 회사는 맞음. 답에 비교어가 없어 자동 회사 판정이 놓침", "003": "조회 차이와 답 문장 모두 맞음. 자동 회사 판정이 '…보다'를 잘못 읽음",
           "026": "증감률 −26.57%를 맞게 답함. 규칙이 key_value(증감액)만 봄", "032": "증감률 −54.79%를 맞게 답함. 규칙이 key_value(증감액)만 봄",
           "046": "증감률 −0.45%를 맞게 답함. 규칙이 key_value(증감액)만 봄", "028": "답 문장의 증가액이 ±0.5% 안. key_value에 백만원 단위가 빠짐",
           "033": "답 문장의 증감액이 맞음(KB금융이라고 적었으나 값은 국민은행). key_value에 단위가 빠짐", "037": "답 문장의 감소액이 맞음. key_value에 단위가 빠짐",
           "047": "답 문장의 증가액이 ±0.5% 안. key_value에 단위가 빠짐"}
    M = "RAG + OpenDART (12/2 개선, 주 결과)"
    rows = []
    for c, lab in (("RAG", "RAG"), (M, "RAG + OpenDART")):
        for q in ([f["qid"] for f in gc[c]["flips"]] + (["human-001", "human-003"] if c == M else [])):
            if q[-3:] not in why:
                continue
            kv, t = h.finals(raw[q])[c]
            rows.append([q, its[q]["question"], its[q]["answer_text"], f"[{lab}] {t}", "자동 채점 오답 → 답 문장 기준 정답", why[q[-3:]]])
    sheet(wb, "H5-4 판정 9건", rows,
          "H5-4: 12/7 자동 채점 규칙으로는 오답인데, 답 문장을 읽으면 정답으로 볼 수 있는 문항(AI 보조 1차 판정). 보고 값(RAG 8, RAG + OpenDART 38)은 바꾸지 않는다. "
          "노란 칸에 '정답' 또는 '오답'과 이유를 적는다. human-067(RAG + OpenDART 답 안에 정답 숫자가 계산 중간값으로만 나옴)은 오답으로 보아 넣지 않았다.")
    out = ROOT / "docs/deliverables/review_h3_h5.xlsx"
    wb.save(out)
    print(out, len(h3["rows"]), len(rows))


if __name__ == "__main__":
    main()
