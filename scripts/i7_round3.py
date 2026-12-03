"""I7 round 3 (12/3): filled round-2 workbooks (evidence2_{writer}_values.xlsx) -> human_test_sheet.csv.
  * every item except the special ones below: merged as the team filled it (수치 출처, 근거 ID (최종), 정답 (최종), 메모).
    An item still marked '[재검색]' or with an empty answer is NOT merged and is listed as pending.
  * unanswerable items 92/93/95/96: regex search over every chunk of that company-year report (all sections, tables
    included). If no topic match has the requested detail within +-WIN characters, the answer becomes '확인할 수 없음',
    gold stays empty, and the search expression with hit counts is appended to the memo. Otherwise the item stays pending.
  * items the team marked [ID매핑대기] (20, 40): the chunk holding the value is located by section + regex (MAP) and
    added to the gold ids; the team's answer is kept. 20 = LG전자/현대자동차 2022 separate income statements.
  * a question the team rewrote is accepted only if the memo records 'original → new'; the sheet's question column
    is updated and '질문을 고쳤나' gets 'original → new'.
  * item 90: not merged; evidence3_90.xlsx shows full-text candidates for '장애, 재해복구, 이중화, 백업, 비상' (+ nearest
    related passages) in 두나무 2022 so the team can pick evidence or rewrite the question.
Only regex and Kiwi BM25 over the corpus are used; no question text enters a system under test.
Usage: .venv/bin/python scripts/i7_round3.py evidence2_박채영_values.xlsx evidence2_백윤우_values.xlsx evidence2_임병건_values.xlsx
       (FINSIGHT_HT_DIR overrides docs/deliverables/human_test for a dry run)"""
import csv
import re
import shutil
import sys

import i7_round2 as r2

D, SHEET = r2.D, r2.SHEET
WIN = 150
# item: (company, year, topic regex, requested-detail regex) -- topic/detail from the memo's --grep keywords
ABSENT = {
    92: ("SK하이닉스", 2023, r"HBM", r"단가|가격|계약|고객"),
    93: ("LG전자", 2022, r"냉장고", r"이익률|영업이익|손익|모델별"),
    95: ("기아", 2022, r"대리점", r"수수료"),
    96: ("SK텔레콤", 2023, r"해지율", r"자치구|구별|연령|서울"),
}
# window hits read by hand on 12/3 (none is the requested per-customer / per-model / per-dealer / per-district value)
REVIEWED = {
    92: {"20240319000684_0030": "메모리 가격 동향 서술", "20240319000684_0049": "HBM3/HBM3E 기술 설명",
         "20240319000684_0050": "HBM 용어 설명", "20240319000684_0065": "HBM3 매출 증가율·고객 수요 서술",
         "20240319000684_0663": "경영진 분석의 시황·실적 서술"},
}
# gold chunks found on the server for items the team marked [ID매핑대기] (item 20 also per the 12/3 instruction)
MAP = {
    20: [("LG전자", 2022, "4. 재무제표", r"\|\s*매출액\s*\|\s*27,791,746", "LG전자 2022 별도 손익계산서 매출액 27,791,746백만원"),
         ("현대자동차", 2022, "4. 재무제표", r"\|\s*매출액\s*\|\s*65,308,350", "현대자동차 2022 별도 손익계산서 매출액 65,308,350백만원")],
    40: [("기아", 2024, "1. 임원 및 직원 등의 현황", r"33,203 \| 4 \| 2,544 \| 37 \| 35,747", "기아 2024 직원 현황표 합계 35,747명")],
}
KW90 = {"장애": r"장애", "재해복구": r"재해\s*복구", "이중화": r"이중화", "백업": r"백업", "비상": r"비상(?!장|근|무)"}
REL90 = r"보안|모니터링|서버|안정성|ISMS|대규모 동시"


def absence(c, n):
    co, y, topic, detail = ABSENT[n]
    s = c[(c.corp_name == co) & (c.fiscal_year == y)]
    near = []
    for cid, t in zip(s.chunk_id, s.text):
        for m in re.finditer(topic, t):
            if re.search(detail, t[max(0, m.start() - WIN):m.end() + WIN]):
                near.append(cid)
                break
    n_topic, n_detail = int(s.text.str.contains(topic).sum()), int(s.text.str.contains(detail).sum())
    left = [g for g in near if g not in REVIEWED.get(n, {})]
    seen = "; ".join(f"{g} {REVIEWED[n][g]}" for g in near if g not in left)
    memo = (f"[부재 확인 12/3] {co} {y} 사업보고서({', '.join(map(str, s.rcept_no.unique()))}) 전체 {len(s)}청크(표·주석·상세표 포함) 정규식 검색: "
            f"/{topic}/ {n_topic}청크, /{detail}/ {n_detail}청크, /{topic}/ 앞뒤 {WIN}자 안에 /{detail}/ {len(near)}청크"
            + (f" (직접 읽음: {seen})" if seen else "") + " → 요청한 세부값 없음, '확인할 수 없음'으로 확정.")
    return left, memo


def find_chunk(c, co, y, sec, pat):
    s = c[(c.corp_name == co) & (c.fiscal_year == y) & c.section_path.str.endswith(sec) & c.text.str.contains(pat)]
    assert len(s) == 1, (co, y, pat, s.chunk_id.tolist())
    return s.chunk_id.iloc[0]


def book90(c, by_id, team):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    s = c[(c.corp_name == "두나무") & (c.fiscal_year == 2022)]
    wb = Workbook()
    ws = wb.active
    ws.title = "키워드 검색"
    bold = Font(bold=True)
    ws.append(["90번 · 서술 요약 · 두나무의 2022년 사업보고서에 따르면 거래 서비스의 시스템 장애를 예방하거나 대응하기 위해 어떤 조치를 마련했나요?"])
    ws.append([f"두나무 2022 사업보고서({', '.join(map(str, s.rcept_no.unique()))}) 전체 {len(s)}청크 정규식 검색. "
               "'비상'은 비상장·비상근·비상무를 뺐다. 팀 2차 값: " + " / ".join(f"{k}={v}" for k, v in team.items() if v)])
    ws.append([])
    ws.append(["키워드", "정규식", "일치 청크 수", "청크 ID · 문맥 (앞뒤 80자)"])
    for cell in ws[ws.max_row]:
        cell.font = bold
    hit_ids = []
    for k, p in KW90.items():
        ctx = []
        for cid, t in zip(s.chunk_id, s.text):
            for m in re.finditer(p, t):
                ctx.append(f"{cid}: …{t[max(0, m.start() - 80):m.end() + 80]}…".replace("\n", " "))
                hit_ids.append(cid)
                break
        ws.append([k, p, len(ctx), "\n".join(ctx) or "(없음)"])
    ws.append([])
    ws.append(["결론: 다섯 키워드가 문항 뜻(시스템 장애 예방·복구)으로 쓰인 청크는 없음. "
               "'후보' 탭은 키워드 일치 청크 + 가장 가까운 관련 문단(보안 인증·이상거래 모니터링·대규모 동시 접속 서버 등) + BM25 상위 10."])
    ws.cell(1, 1).font = bold
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for col_l, wd in zip("ABCD", [12, 22, 10, 120]):
        ws.column_dimensions[col_l].width = wd
    # candidates, full text
    q = ("두나무 거래 서비스 시스템 장애 예방 대응 조치 " + " ".join(KW90))
    cand = [(cid, "팀이 고른 근거", "") for cid in (r2.split(team.get("근거 ID")) or ["20230331003960_0029"]) if cid in by_id]
    cand += [(cid, "키워드 일치 (문맥 확인)", "") for cid in dict.fromkeys(hit_ids)]
    rel = s[s.text.str.contains(REL90) & s.section_path.str.startswith("II.")]
    cand += [(cid, "관련 문단 (" + "·".join(sorted(set(re.findall(REL90, t)))) + ")", "") for cid, t in zip(rel.chunk_id, rel.text)]
    cand += [(cid, "BM25 상위", sc) for cid, sc in r2.bm25(s, q, 10)]
    merged = {}
    for cid, tag, sc in cand:
        if cid in merged:
            t0, s0 = merged[cid]
            merged[cid] = (t0 + (" + BM25" if sc != "" else ""), sc if sc != "" else s0)
        else:
            merged[cid] = (tag, sc)
    rows = [(cid, t, sc) for cid, (t, sc) in merged.items()]
    sh = wb.create_sheet("후보")
    sh.append(["구분", "청크 ID", "섹션", "BM25", "본문 전체"])
    for cell in sh[1]:
        cell.font = bold
    for cid, tag, sc in rows:
        txt, cont = r2.full_text(c, by_id, cid)
        sh.append([tag, cid, by_id[cid]["section_path"], sc, txt])
        if cont and cont not in merged:
            sh.append([f"{tag} → 다음 청크 (같은 섹션 표, 이어질 수 있음)", cont, by_id[cont]["section_path"], "", by_id[cont]["text"]])
    for row in sh.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for col_l, wd in zip("ABCDE", [26, 22, 30, 7, 110]):
        sh.column_dimensions[col_l].width = wd
    sh.freeze_panes = "A2"
    wb.save(D / "evidence3_90.xlsx")
    return len(rows)


def main(paths):
    c = r2.corpus()
    by_id = {r["chunk_id"]: r for r in c.to_dict("records")}
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    col = {k: next(x for x in rows[0] if x.startswith(k)) for k in ("질문", "질문을", "수치 출처", "정답", "근거", "메모")}
    idx = {int(r["번호"]): r for r in rows}
    got, pending, bad_ids, merged, notes = {}, [], [], [], {}
    for p in paths:
        for x in r2.read_filled(p):
            n = int(float(x["번호"]))
            old = idx[n][col["질문"]].strip()
            if old != x["질문"]:  # team rewrote the question; the memo must carry 'old → new'
                assert re.search(re.escape(old) + r"\s*→\s*" + re.escape(x["질문"]), x["메모"]), f"{n}: 질문 수정 기록 없음 ({p})"
                x["edit"] = f"{old} → {x['질문']}"
            got[n] = x
    for n, x in sorted(got.items()):
        gold = r2.split(x["근거 ID"])
        if n == 90:
            continue
        if n in ABSENT:
            near, memo = absence(c, n)
            if near:
                pending.append((n, f"부재 검색에 걸린 청크 {near} — 사람이 확인 필요"))
                continue
            x["정답"], gold = "확인할 수 없음", []
            x["메모"] = (x["메모"] + " " if x["메모"] else "") + memo
            notes[n] = memo
        for co, y, sec, pat, what in MAP.get(n, []):
            g = find_chunk(c, co, y, sec, pat)
            if g not in gold:
                gold.append(g)
                x["메모"] = (x["메모"] + " " if x["메모"] else "") + f"[12/3 ID 매핑] {what} 청크 {g} 추가."
                notes.setdefault(n, []).append(g)
        bad_ids += [(n, g) for g in gold if g not in by_id]
        if "[재검색]" in x["메모"] or not x["정답"]:
            pending.append((n, "[재검색] 또는 빈 정답"))
            continue
        x["근거 ID"] = ";".join(gold)
        merged.append(x)
    assert not bad_ids, bad_ids
    shutil.copy(SHEET, SHEET.with_suffix(".before_round2_merge.csv"))
    for x in merged:
        r = idx[int(float(x["번호"]))]
        r[col["수치 출처"]], r[col["근거"]], r[col["정답"]] = x["수치 출처"], x["근거 ID"], x["정답"]
        if x.get("edit"):
            r[col["질문"]], r[col["질문을"]] = x["질문"], x["edit"]
        if x["메모"]:
            r[col["메모"]] = x["메모"]
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n90 = book90(c, by_id, {k: got.get(90, {}).get(k, "") for k in ("근거 ID", "정답", "메모")})
    empty = [int(r["번호"]) for r in rows if not r[col["정답"]].strip()]
    print({"received": len(got), "merged": len(merged), "question_edits": sorted(int(float(x["번호"])) for x in merged if x.get("edit")), "pending": pending, "item90_candidates": n90,
           "sheet_items_without_answer": empty})
    for n, m in notes.items():
        print(n, m)


if __name__ == "__main__":
    main(sys.argv[1:])
