"""H1 extra (post-hoc): do gold chunks contain the question's company name / year, and which sections BM25 ranks first."""
import json, re, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from finsight.query_meta import ALIASES, PERIOD_OFFSET  # noqa: E402
c = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id")
its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
R = json.loads((ROOT / "outputs/midterm/human_test/rankings.json").read_text())
H1 = json.loads((ROOT / "outputs/midterm/addenda/h1.json").read_text())
new = json.loads((ROOT / "outputs/midterm/addenda/rankings_h1.json").read_text())["rankings"]
name = lambda cid: any(a in c.text[cid] for a in ALIASES[c.corp_name[cid]])
year = lambda cid, x: any(str(y) in c.text[cid] for y in x["fiscal_year"])
def st(ids):
    return {"chunks": len(ids), "company_name": sum(name(i) for i, _ in ids), "year": sum(year(i, x) for i, x in ids),
            "both": sum(name(i) and year(i, x) for i, x in ids), "table": sum(bool(c.is_table[i]) for i, _ in ids)}
GEN = r"임원 및 직원 등의 현황|주주에 관한 사항|회사의 연혁|임원의 보수|1\. 회사의 개요|이사회에 관한 사항|상세표|배당에 관한 사항"
FIN = r"III\. 재무에 관한 사항 > [1-5]\.|IV\. 이사의 경영진단"
out = {}
qs = [its[q] for q in R["qids"]]
for lab, sel in (("numeric 70", lambda x: x["type"] != 4), ("narrative 20", lambda x: x["type"] == 4)):
    ii = [i for i, x in enumerate(qs) if sel(x)]
    out[lab] = {"gold": st([(g, qs[i]) for i in ii for g in qs[i]["gold_chunk_ids"]])}
    for n, rk in (("Kiwi BM25", R["rankings"]["Kiwi BM25"]), ("Kiwi BM25 + 필터", new["Kiwi BM25 + 필터"]), ("미세조정 KURE + RRF + 필터", R["rankings"]["미세조정 KURE + RRF + 필터"])):
        sec = [c.section_path[rk[i][0]] for i in ii]
        out[lab][n] = {"top1": st([(rk[i][0], qs[i]) for i in ii]), "top1_general_section": sum(bool(re.search(GEN, s)) for s in sec),
                       "top1_financial_section": sum(bool(re.search(FIN, s)) for s in sec)}
(ROOT / "outputs/midterm/addenda/h1_extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False))
from finsight.numbers import find_amounts
from numeric_qa_v2 import figures
for n in ("Kiwi BM25", "미세조정 KURE + RRF + 필터"):
    for d in H1["relaxed"][n]["detail"]:
        x = its[d["qid"]]
        vs = {f for a in find_amounts(x["answer_text"]) if abs(a) >= 1000 for f in figures(a) if len(f.replace(",", "")) >= 4}
        for k in d["chunks"][:2]:
            t = c.text[k["id"]]
            m = [l[:170] for l in t.split("\n") for f in vs if re.search(r"(?<![\d,])" + re.escape(f) + r"(?![\d,])", l)][:1]
            print(n[:6], d["qid"], k["corp"], k["year"], c.section_path[k["id"]][-25:], "|", m)
