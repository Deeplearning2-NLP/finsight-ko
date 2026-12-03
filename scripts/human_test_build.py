"""G4: filled human_test_sheet.csv -> data/eval/human_test.jsonl (+ 30-item independent cross-check sheets).
Checks: chunk ids exist in corpus_a, company names are among the 10, years in 2022-2024, numeric answers parse to KRW.
Usage: python scripts/human_test_build.py   (after the team fills docs/deliverables/human_test/human_test_sheet.csv)"""
import csv
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finsight.numbers import parse_krw  # noqa: E402

COMP = ["삼성전자", "SK하이닉스", "LG전자", "현대자동차", "기아", "SK텔레콤", "한국전력공사", "국민은행", "HMM", "두나무"]
TYPE = {"단일 수치": 1, "연도 비교": 2, "기업 비교": 3, "서술 요약": 4, "답 없는 질문": 5}
D = ROOT / "docs/deliverables/human_test"


def main():
    corpus = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str})
    ids, text = set(corpus.chunk_id), dict(zip(corpus.chunk_id, corpus.text))
    rows = list(csv.DictReader(open(D / "human_test_sheet.csv", encoding="utf-8-sig")))
    col = {k: next(c for c in rows[0] if c.startswith(k)) for k in ("질문", "회사", "사업연도", "수치 출처", "정답", "근거", "메모")}
    items, problems = [], []
    for r in rows:
        q = r[col["질문"]].strip()
        if not q:
            continue
        t = TYPE[r["유형"]]
        corps = [c.strip() for c in r[col["회사"]].replace(",", ";").split(";") if c.strip()]
        years = [int(y) for y in r[col["사업연도"]].replace(",", ";").split(";") if y.strip().isdigit()]
        gold = [g.strip() for g in r[col["근거"]].replace(",", ";").split(";") if g.strip()]
        bad = [g for g in gold if g not in ids]
        if bad or any(c not in COMP for c in corps) or any(y not in (2022, 2023, 2024) for y in years) or (t != 5 and not gold):
            problems.append({"번호": r["번호"], "bad_ids": bad, "corps": corps, "years": years, "no_gold": t != 5 and not gold})
        ans = r[col["정답"]].strip()
        val = parse_krw(ans.replace(" ", "")) if t in (1, 2, 3) else None
        x = {"qid": f"human-{int(r['번호']):03d}", "type": t, "question": q, "corp": corps, "fiscal_year": years,
             "gold_chunk_ids": [g for g in gold if g in ids], "answer_text": ans, "answer_value": val, "answer_alt": None,
             "num_group": {"6계정": "6계정 안", "확장": "계정 확장", "본문": "API 밖"}.get(r[col["수치 출처"]].strip()[:3].strip(), "미기재"),
             "in_6_accounts": r[col["수치 출처"]].strip().startswith("6계정"), "writer": r["작성자"],
             "generated_by": f"human:{r['작성자']}", "origin": "human",
             "authoring": "원문 확인 후 작성" if "[원문 확인 후 작성]" in r[col["메모"]] else "원문 보기 전 작성", "split": "human_test", "notes": r[col["메모"]],
             "review": {"status": "pending", "history": []}}
        if t in (1, 2, 3) and val is not None and gold and not any(f"{round(abs(val) / u):,}" in text[g] for g in gold if g in text for u in (1, 1e3, 1e6, 1e8)):
            problems.append({"번호": r["번호"], "warn": "정답 숫자가 근거 청크에서 바로 보이지 않음(단위·계산 확인)"})
        items.append(x)
    with open(ROOT / "data/eval/human_test.jsonl", "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # 30-item independent cross-check (6 per type), two reviewers who did not write the item
    rng = random.Random(42)
    pick = []
    for t in TYPE.values():
        pool = [x for x in items if x["type"] == t]
        pick += rng.sample(pool, min(6, len(pool)))
    hdr = ["번호", "qid", "유형", "질문", "정답", "근거 청크 ID", "근거 청크 텍스트(최대 3개)", "질문 명확(Y/N)", "정답 하나(Y/N)",
           "근거 맞음(Y/N)", "판정(통과/수정/폐기)", "메모"]
    for rv in ("A", "B"):
        fp = D / f"review_eval_{rv}.csv"
        if fp.exists() and any(r.get("판정(통과/수정/폐기)", "").strip() for r in csv.DictReader(open(fp, encoding="utf-8-sig"))):
            print(f"{fp.name}: 판정이 들어 있어 다시 쓰지 않음")
            continue
        order = list(pick)
        random.Random(f"42-{rv}").shuffle(order)
        with open(D / f"review_eval_{rv}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            for n, x in enumerate(order, 1):
                ev = "\n\n".join(f"[{g}]\n{text[g]}" for g in x["gold_chunk_ids"][:3]) or "(근거 없음: 답 없는 질문)"
                w.writerow([n, x["qid"], [k for k, v in TYPE.items() if v == x["type"]][0], x["question"], x["answer_text"],
                            ", ".join(x["gold_chunk_ids"]), ev, "", "", "", "", ""])
    (D / "review_key_eval.json").write_text(json.dumps({"seed": 42, "qids": [x["qid"] for x in pick]}, indent=1))
    print(json.dumps({"items": len(items), "by_type": {k: sum(x["type"] == v for x in items) for k, v in TYPE.items()},
                      "problems": problems}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
