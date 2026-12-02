"""I7: evidence-candidate workbooks for the human-written test items, so the team can mark gold chunks without the server.
  ingest: team step-1 workbooks -> human_test_sheet.csv (python scripts/i7_evidence_xlsx.py ingest a.xlsx b.xlsx ...)
  make : human_test_sheet.csv (질문·회사·연도·수치 출처 filled) -> docs/deliverables/human_test/evidence_{작성자}.xlsx
         per item: top-20 Kiwi BM25 chunks inside the given company/year (same as find_evidence.py; the systems under test
         do not shape the candidates), and for numeric items OpenDART value candidates from the cache for the sheet's
         company x year (6 accounts, statement accounts named in the question, key-info tables on keywords). The S2
         lookup planner is NOT used, so no question text enters a system under test. No API call.
         Columns for the team: 근거 ID, 정답, 메모(--grep 키워드 for a re-search).
  merge: filled evidence_*.xlsx -> 근거/정답/메모 columns of human_test_sheet.csv (backup kept). Then run
         human_test_build.py (30-item cross-check sheets, independent; --consensus is not used).
  grep : python scripts/i7_evidence_xlsx.py grep  -> re-search items whose 메모 has '--grep 키워드' and add sheets.
Usage: .venv/bin/python scripts/i7_evidence_xlsx.py make|merge|grep"""
import csv
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from finsight.query_meta import extract  # noqa: E402
from finsight.tokenize import TOKENIZERS  # noqa: E402

import os
D = Path(os.environ.get("FINSIGHT_HT_DIR", ROOT / "docs/deliverables/human_test"))
SHEET = D / "human_test_sheet.csv"
K = 20
NUMERIC = {"단일 수치", "연도 비교", "기업 비교"}


def read_sheet():
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    col = {k: next(c for c in rows[0] if c.startswith(k)) for k in ("질문", "회사", "사업연도", "수치 출처", "정답", "근거", "메모")}
    return rows, col


def split(s):
    return [t.strip() for t in str(s or "").replace(",", ";").split(";") if t.strip()]


_TOK = {}


def candidates(c, q, corps, years, grep=None, k=K):
    from rank_bm25 import BM25Okapi
    m = extract(q)
    corps, years = corps or m["companies"], years or m["fiscal_years"]
    sel = c
    if corps:
        sel = sel[sel.corp_name.isin(corps)]
    if years:
        sel = sel[sel.fiscal_year.isin(years)]
    if grep:
        sel = sel[sel.text.str.contains(grep, regex=True)]
    if sel.empty:
        return []
    tok = TOKENIZERS["kiwi_content"]
    for cid, t in zip(sel.chunk_id, sel.text):  # tokenize each chunk once (same tokens as find_evidence.py)
        if cid not in _TOK:
            _TOK[cid] = tok(t)
    s = BM25Okapi([_TOK[cid] for cid in sel.chunk_id]).get_scores(tok(q))
    out = []
    for i in np.argsort(-s)[:k]:
        r = sel.iloc[i]
        out.append([r.chunk_id, r.corp_name, int(r.fiscal_year), r.section_path, round(float(s[i]), 1),
                    re.sub(r"\s+", " ", r.text)[:400]])
    return out


KEYINFO = re.compile(r"직원|임직원|종업원|급여|연봉|배당|보수|최대주주|지분")
ACC6_NAMES = ["매출액", "영업이익", "당기순이익", "자산총계", "부채총계", "자본총계"]


def opendart_hint(q, corps, years, fin6):
    """Value candidates from the cached OpenDART data for the sheet's company x year. Deliberately NOT the S2 lookup
    planner (system under test): the question text is only used for a plain substring match of account names and a
    keyword check for the key-information tables. Text for the team to check, never gold. No API call."""
    import numeric_qa_v2 as v2
    import numeric_qa as nq
    if not corps or not years:
        return "(시트에 회사·연도가 없어 조회값 후보 없음)"
    qn, out = v2.norm(q), []
    for c in corps:
        if c not in v2.COMPANIES:
            out.append(f"{c}: 10개사 밖")
            continue
        for y in years:
            six = [f"{a} {nq.krw_words(fin6[(c, y, a)])}" for a in ACC6_NAMES if (c, y, a) in fin6]
            out.append(f"[{c} {y} 6계정] " + (", ".join(six) if six else "값 없음(013)"))
            names = {r["account_nm"] for r in v2.full_rows(c, y)}
            hit = sorted((n for n in names if len(v2.norm(n)) >= 2 and v2.norm(n) in qn and n not in ACC6_NAMES),
                         key=lambda n: -len(v2.norm(n)))[:4]
            for n in hit:
                r = v2.lookup("재무제표", n, c, y, "", fin6)
                if r:
                    out.append(f"[{c} {y} 재무제표] {r[2]} {v2.fmt(r[0], r[1])}")
            if KEYINFO.search(q):
                for lab, m in (("직원 수", ("empSttus", "headcount")), ("연간 급여 총액", ("empSttus", "total_salary")),
                               ("보통주 주당 현금배당금", ("alotMatter", "dps")), ("현금배당성향", ("alotMatter", "payout")),
                               ("현금배당금 총액", ("alotMatter", "div_total")), ("이사·감사 보수총액", ("hmvAuditAllSttus", "total_pay")),
                               ("최대주주 등 지분율", ("hyslrSttus", "major_share"))):
                    r = v2.lookup("주요정보", m, c, y, "", fin6)
                    if r:
                        out.append(f"[{c} {y} 주요정보] {lab} {v2.fmt(r[0], r[1])}")
    return " / ".join(out)


def write_book(path, items):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "문항"
    head = ["번호", "유형", "질문", "회사", "사업연도", "수치 출처 (고를 칸: 6계정 / 확장 / 본문)",
            "OpenDART 조회값 후보 (확인용, 정답 아님)", "근거 ID (고를 칸, 여러 개면 ';')", "정답 (고를 칸)",
            "메모 (후보에 없으면 '--grep 키워드')"]
    ws.append(head)
    for x in items:
        ws.append([x["번호"], x["유형"], x["질문"], ";".join(x["corps"]), ";".join(map(str, x["years"])), x["src"],
                   x["hint"], x["근거"], x["정답"], x["메모"]])
    fill = PatternFill("solid", fgColor="FFF2CC")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for r in range(2, len(items) + 2):
        for cidx in (6, 8, 9, 10):
            ws.cell(r, cidx).fill = fill
        for cidx in range(1, 11):
            ws.cell(r, cidx).alignment = Alignment(wrap_text=True, vertical="top")
    for i, w in enumerate([6, 10, 45, 16, 10, 14, 60, 28, 28, 24], 1):
        ws.column_dimensions[chr(64 + i)].width = w
    ws.freeze_panes = "C2"
    for x in items:
        sh = wb.create_sheet(f"{x['번호']}번")
        sh.append([f"{x['번호']}번 · {x['유형']} · {x['질문']}"])
        sh.append(["순위", "청크 ID", "회사", "연도", "섹션", "BM25", "본문 앞 400자"])
        for j, cnd in enumerate(x["cands"], 1):
            sh.append([j] + cnd)
        if not x["cands"]:
            sh.append(["", "후보 없음 — 회사·연도를 확인하거나 메모에 '--grep 키워드'"])
        for cell in sh[2]:
            cell.font = Font(bold=True)
        for row in sh.iter_rows(min_row=3):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for col_l, w in zip("ABCDEFG", [5, 22, 10, 6, 30, 7, 90]):
            sh.column_dimensions[col_l].width = w
    wb.save(path)


def make(only_grep=False):
    import numeric_qa as nq
    rows, col = read_sheet()
    c = pd.read_json(ROOT / "data/processed/corpus_a_unitfix_AB.jsonl", lines=True, dtype={"chunk_id": str})
    fin6 = nq.load_fin()
    by_writer = {}
    for r in rows:
        q = r[col["질문"]].strip()
        if not q:
            continue
        memo = r[col["메모"]].strip()
        g = re.search(r"--grep\s+(\S+)", memo)
        if only_grep and not g:
            continue
        corps, years = split(r[col["회사"]]), [int(y) for y in split(r[col["사업연도"]]) if y.isdigit()]
        x = {"번호": int(r["번호"]), "유형": r["유형"], "질문": q, "corps": corps, "years": years,
             "src": r[col["수치 출처"]].strip(), "근거": r[col["근거"]].strip(), "정답": r[col["정답"]].strip(), "메모": memo,
             "cands": candidates(c, q, corps, years, g.group(1) if g else None),
             "hint": opendart_hint(q, corps, years, fin6) if r["유형"] in NUMERIC else ""}
        by_writer.setdefault(r["작성자"], []).append(x)
    if not by_writer:
        print("시트에 질문이 아직 없음")
        return
    for w, its in by_writer.items():
        p = D / (f"evidence_{w}_grep.xlsx" if only_grep else f"evidence_{w}.xlsx")
        write_book(p, its)
        print(f"{p}  문항 {len(its)}  후보 없음 {sum(not x['cands'] for x in its)}")


def ingest(paths):
    """Team's step-1 workbooks (sheet '문항', old layout with '6계정 Y/N') -> human_test_sheet.csv.
    Y -> 수치 출처 '6계정'; N on a numeric item is left blank and picked in the evidence workbook (확장 / 본문)."""
    from openpyxl import load_workbook
    rows, col = read_sheet()
    idx = {int(r["번호"]): r for r in rows}
    fix = next((c for c in rows[0] if c.startswith("질문을 고쳤나")), None)
    n = 0
    for p in paths:
        ws = load_workbook(p, read_only=True, data_only=True)["문항"]
        it = ws.iter_rows(values_only=True)
        head = [str(h or "") for h in next(it)]
        h = {k: next(i for i, c in enumerate(head) if c.startswith(k)) for k in ("번호", "작성자", "유형", "질문 (", "회사", "사업연도", "OpenDART 6계정", "질문을 고쳤나", "메모")}
        for v in it:
            if v[h["번호"]] is None or not str(v[h["질문 ("]] or "").strip():
                continue
            r = idx[int(v[h["번호"]])]
            assert r["작성자"] == v[h["작성자"]] and r["유형"] == v[h["유형"]], f"번호 {v[0]}: 작성자/유형 불일치"
            r[col["질문"]] = str(v[h["질문 ("]]).strip()
            r[col["회사"]] = str(v[h["회사"]] or "").strip()
            r[col["사업연도"]] = str(v[h["사업연도"]] or "").strip()
            yn = str(v[h["OpenDART 6계정"]] or "").strip().upper()
            r[col["수치 출처"]] = "6계정" if yn.startswith("Y") else ""
            if fix and v[h["질문을 고쳤나"]]:
                r[fix] = str(v[h["질문을 고쳤나"]]).strip()
            if v[h["메모"]]:
                r[col["메모"]] = str(v[h["메모"]]).strip()
            n += 1
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"ingested {n} items -> {SHEET}")


def merge():
    from openpyxl import load_workbook
    rows, col = read_sheet()
    idx = {int(r["번호"]): r for r in rows}
    got = 0
    for p in sorted(D.glob("evidence_*.xlsx")):
        ws = load_workbook(p, read_only=True)["문항"]
        for v in list(ws.iter_rows(min_row=2, values_only=True)):
            if v[0] is None or int(v[0]) not in idx:
                continue
            r = idx[int(v[0])]
            for ci, k in ((5, "수치 출처"), (7, "근거"), (8, "정답"), (9, "메모")):
                if v[ci] not in (None, ""):
                    r[col[k]] = str(v[ci]).strip()
                    got += 1
    shutil.copy(SHEET, SHEET.with_suffix(".before_merge.csv"))
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"merged {got} cells -> {SHEET} (backup {SHEET.with_suffix('.before_merge.csv').name}); next: human_test_build.py")


if __name__ == "__main__":
    if sys.argv[1] == "ingest":
        ingest(sys.argv[2:])
    else:
        {"make": make, "merge": merge, "grep": lambda: make(only_grep=True)}[sys.argv[1]]()
