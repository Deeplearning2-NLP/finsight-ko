"""I7 round 2: filled evidence workbooks -> (a) merge finished items into human_test_sheet.csv, (b) per-writer round-2
workbooks for items whose memo has '[재검색]' or whose answer is empty.
Round-2 workbook, per item:
  A. chunks the team already picked, full text (table chunks: section / unit / header lines are inside the chunk; if the
     table continues in the next chunk of the same section, that chunk is shown too so the total rows are visible)
  B. 10 re-searched candidates, full text: Kiwi BM25 inside the sheet's company/year, query = question + memo request
     text, restricted to chunks matching each '--grep 키워드' of the memo (falls back to no restriction if none match)
  C. company comparison items whose picked chunks cover only one company: 10 candidates per missing company (first up
     to 5 from the same report section as the picked chunks, i.e. the parallel table; the rest by BM25)
Only Kiwi BM25 (protocol section 1) is used; no question text enters a system under test.
Usage: .venv/bin/python scripts/i7_round2.py filled_1.xlsx filled_2.xlsx filled_3.xlsx
       (FINSIGHT_HT_DIR overrides docs/deliverables/human_test for a dry run)"""
import csv
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from finsight.tokenize import TOKENIZERS  # noqa: E402

D = Path(os.environ.get("FINSIGHT_HT_DIR", ROOT / "docs/deliverables/human_test"))
SHEET = D / "human_test_sheet.csv"
K = 10
_TOK = {}


def split(s):
    return [t.strip() for t in re.split(r"[;,\n]", str(s or "")) if t.strip()]


def corpus():
    c = pd.read_json(ROOT / "data/processed/corpus_a_unitfix_AB.jsonl", lines=True, dtype={"chunk_id": str})
    c["fiscal_year"] = c.fiscal_year.astype(int)
    return c


def bm25(sel, q, k, exclude=()):
    from rank_bm25 import BM25Okapi
    sel = sel[~sel.chunk_id.isin(set(exclude))]
    if sel.empty:
        return []
    tok = TOKENIZERS["kiwi_content"]
    for cid, t in zip(sel.chunk_id, sel.text):
        if cid not in _TOK:
            _TOK[cid] = tok(t)
    s = BM25Okapi([_TOK[c] for c in sel.chunk_id]).get_scores(tok(q))
    return [(sel.iloc[i].chunk_id, round(float(s[i]), 1)) for i in np.argsort(-s)[:k]]


def full_text(c, by_id, cid):
    """Chunk text; for a table chunk also the next chunk of the same report section if it is a table too."""
    r = by_id.get(cid)
    if r is None:
        return f"(청크 ID {cid} 없음 — 오타 확인)", None
    rno, n = cid.rsplit("_", 1)
    nxt = by_id.get(f"{rno}_{int(n) + 1:0{len(n)}d}")
    cont = None
    if str(r["is_table"]) == "True" and nxt is not None and nxt["section_path"] == r["section_path"] and str(nxt["is_table"]) == "True":
        cont = nxt["chunk_id"]
    return r["text"], cont


def read_filled(p):
    from openpyxl import load_workbook
    ws = load_workbook(p, read_only=True, data_only=True)["문항"]
    it = ws.iter_rows(values_only=True)
    head = [str(h or "") for h in next(it)]
    h = {k: next(i for i, c in enumerate(head) if c.startswith(k)) for k in ("번호", "유형", "질문", "회사", "사업연도", "수치 출처", "근거 ID", "정답", "메모")}
    out = []
    for v in it:
        if v[h["번호"]] is None:
            continue
        out.append({k: ("" if v[i] is None else str(v[i]).strip()) for k, i in h.items()})
    return out


def main(paths):
    c = corpus()
    by_id = {r["chunk_id"]: r for r in c.to_dict("records")}
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    col = {k: next(x for x in rows[0] if x.startswith(k)) for k in ("질문", "회사", "사업연도", "수치 출처", "정답", "근거", "메모")}
    idx = {int(r["번호"]): r for r in rows}
    done, todo, bad_ids = [], [], []
    for p in paths:
        for x in read_filled(p):
            n = int(float(x["번호"]))
            r = idx[n]
            assert r[col["질문"]].strip() == x["질문"], f"{n}: 질문이 1단계 시트와 다름 ({p})"
            x["번호"], x["작성자"] = n, r["작성자"]
            gold = split(x["근거 ID"])
            bad_ids += [(n, g) for g in gold if g not in by_id]
            if "[재검색]" in x["메모"] or not x["정답"]:
                todo.append(x)
            else:
                done.append(x)
    # (a) merge finished items
    shutil.copy(SHEET, SHEET.with_suffix(".before_round1_merge.csv"))
    for x in done:
        r = idx[x["번호"]]
        r[col["수치 출처"]], r[col["근거"]], r[col["정답"]] = x["수치 출처"], ";".join(split(x["근거 ID"])), x["정답"]
        if x["메모"]:
            r[col["메모"]] = x["메모"]
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # (b) round-2 workbooks
    by_w, one_co = {}, 0
    for x in todo:
        corps, years = split(x["회사"]), [int(y) for y in split(x["사업연도"]) if y.isdigit()]
        picked = [g for g in split(x["근거 ID"]) if g in by_id]
        base = c
        if corps:
            base = base[base.corp_name.isin(corps)]
        if years:
            base = base[base.fiscal_year.isin(years)]
        cross = [g for g in re.findall(r"\d{14}_\d{4}", x["메모"]) if g in by_id and g not in picked]
        greps = [g.strip() for g in re.findall(r"--grep\s+(.+?)(?=\s*(?:교차근거|\.\s|\.$|;|\n|$))", x["메모"]) if g.strip()]
        # query = question + grep words + the request sentences ("…필요"); explanations ("제외", "확인") are left out
        need = [t.strip() for t in re.split(r"(?<=[.;])\s+", re.sub(r"\[재검색\]|--grep.*", " ", x["메모"])) if "필요" in t]
        q = " ".join([x["질문"]] + greps + need).strip()

        def narrow(frame):
            notes = []
            for g in greps:
                for how, m in (("구절", frame.text.str.contains(g, regex=False)),
                               ("모든 낱말", np.logical_and.reduce([frame.text.str.contains(w, regex=False) for w in g.split()])),
                               ("한 낱말 이상", np.logical_or.reduce([frame.text.str.contains(w, regex=False) for w in g.split()]))):
                    if m.any():
                        frame = frame[m]
                        notes.append(f"'{g}' {how} 일치")
                        break
                else:
                    notes.append(f"'{g}' 일치 없음 → 거르지 않음")
            return frame, notes

        sel, notes = narrow(base)
        x["grep_note"] = (", ".join(notes) + f" → {len(sel)}청크" if greps else "grep 없음") + (" · 요청문을 질의에 붙임" if need else "")
        x["A"] = picked + cross
        x["B"] = [(g, sc, "") for g, sc in bm25(sel, q, K, exclude=x["A"])]
        if len(x["B"]) < K:  # few chunks match the keyword -> fill up from the unrestricted company/year search
            x["B"] += [(g, sc, "키워드 밖") for g, sc in bm25(base, q, K - len(x["B"]), exclude=x["A"] + [g for g, _, _ in x["B"]])]
        x["C"] = {}
        if x["유형"] == "기업 비교" and len(corps) >= 2:
            have = {by_id[g]["corp_name"] for g in x["A"]}
            if len(have & set(corps)) < len(corps):
                secs = {by_id[g]["section_path"] for g in x["A"]}
                for co in corps:
                    if co in have:
                        continue
                    s2 = c[c.corp_name == co]
                    if years:
                        s2 = s2[s2.fiscal_year.isin(years)]
                    s0 = s2
                    s2, _ = narrow(s2)
                    same = bm25(s2[s2.section_path.isin(secs)], q, K // 2) if secs else []  # parallel table
                    rest = bm25(s2, q, K - len(same), exclude=[g for g, _ in same] + x["A"])
                    lst = [(g, sc, "같은 섹션") for g, sc in same] + [(g, sc, "") for g, sc in rest]
                    if len(lst) < K:
                        lst += [(g, sc, "키워드 밖") for g, sc in bm25(s0, q, K - len(lst), exclude=x["A"] + [g for g, _, _ in lst])]
                    x["C"][co] = lst
                one_co += 1
        by_w.setdefault(x["작성자"], []).append(x)
    for w, its in by_w.items():
        write_book(D / f"evidence2_{w}.xlsx", its, by_id, c)
    print(f"merged {len(done)} / round 2 {len(todo)} ({ {w: len(v) for w, v in by_w.items()} }), "
          f"one-company comparison {one_co}, bad chunk ids {bad_ids}")
    return done, todo, bad_ids


def write_book(path, items, by_id, c):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "문항"
    ws.append(["번호", "유형", "질문", "회사", "사업연도", "1차 근거 ID", "1차 정답", "1차 메모", "다시 찾은 방식",
               "다른 회사 후보 필요", "수치 출처 (6계정 / 확장 / 본문)", "근거 ID (최종, ';')", "정답 (최종)", "메모"])
    fill = PatternFill("solid", fgColor="FFF2CC")
    for x in items:
        ws.append([x["번호"], x["유형"], x["질문"], x["회사"], x["사업연도"], x["근거 ID"], x["정답"], x["메모"], x["grep_note"],
                   ", ".join(x["C"]) if x["C"] else "", x["수치 출처"], ";".join(x["A"]), x["정답"], ""])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for r in range(2, len(items) + 2):
        for ci in (11, 12, 13, 14):
            ws.cell(r, ci).fill = fill
        for ci in range(1, 15):
            ws.cell(r, ci).alignment = Alignment(wrap_text=True, vertical="top")
    for i, wd in enumerate([6, 10, 40, 16, 9, 26, 22, 30, 26, 14, 12, 28, 24, 20]):
        ws.column_dimensions[chr(65 + i)].width = wd
    ws.freeze_panes = "D2"
    bold = Font(bold=True)
    for x in items:
        sh = wb.create_sheet(f"{x['번호']}번")
        sh.append([f"{x['번호']}번 · {x['유형']} · {x['질문']}"])
        sh.append([f"회사 {x['회사']} · 연도 {x['사업연도']} · 1차 메모: {x['메모']}"])
        sh.cell(1, 1).font = bold

        def block(title, ids_scores):
            sh.append([])
            sh.append([title])
            sh.cell(sh.max_row, 1).font = bold
            sh.append(["구분", "청크 ID", "회사", "연도", "섹션", "BM25", "본문 전체"])
            for cell in sh[sh.max_row]:
                cell.font = bold
            if not ids_scores:
                sh.append(["", "(없음)"])
            for tag, cid, sc in ids_scores:
                txt, cont = full_text(c, by_id, cid)
                r = by_id.get(cid, {})
                sh.append([tag, cid, r.get("corp_name", ""), r.get("fiscal_year", ""), r.get("section_path", ""), sc, txt])
                if cont:
                    rc = by_id[cont]
                    sh.append([f"{tag} → 다음 청크 (같은 섹션 표, 이어질 수 있음)", cont, rc["corp_name"], rc["fiscal_year"], rc["section_path"], "", rc["text"]])
        block("A. 팀이 고른 청크 + 메모의 교차근거 (본문 전체)", [("고름" if g in split(x["근거 ID"]) else "교차근거", g, "") for g in x["A"]])
        block(f"B. 다시 찾은 후보 {K}개 ({x['grep_note']})",
              [(f"후보 {i}" + (f" ({t})" if t else ""), g, sc) for i, (g, sc, t) in enumerate(x["B"], 1)])
        for co, lst in x["C"].items():
            block(f"C. 다른 회사 후보: {co} ({K}개, 앞쪽은 팀이 고른 청크와 같은 섹션)",
                  [(f"{co} {i}" + (f" ({t})" if t else ""), g, sc) for i, (g, sc, t) in enumerate(lst, 1)])
        for row in sh.iter_rows(min_row=3):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for col_l, wd in zip("ABCDEFG", [12, 22, 10, 6, 28, 7, 110]):
            sh.column_dimensions[col_l].width = wd
    wb.save(path)


if __name__ == "__main__":
    main(sys.argv[1:])
