"""RQ2 add-on (dev only): does unit-normalising the retrieved table text fix RAG (S1) scale errors?

Same questions, retrieval and prompt as S1 in scripts/numeric_qa.py (v2 retrieval on the unit-fixed corpus AB,
contexts data/eval/qa_contexts_v1_unitfix_AB.jsonl). Before the LLM reads a chunk, Python rewrites every amount cell
of a table that has a "(단위: X)" line:
  s1_unitcell : "3,512,847" -> "3,512,847백만원"                          (unit on every cell; peer-review suggestion)
  s1_krw      : "3,512,847" -> "3조 5,128억 4,700만원"                     (already converted to 원 by Python)
Scored like numeric_qa.py: strict (+-0.5% of answer_value / answer_alt) and unit-free (10^k scale allowed).
Usage: CUDA_VISIBLE_DEVICES=0 /mnt/urp_jwl_shared/bk/vllm-venv/bin/python scripts/numeric_qa_norm.py generate
       .venv/bin/python scripts/numeric_qa_norm.py grade      -> outputs/midterm/qa_norm_dev.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
M = ROOT / "outputs/midterm"
CTX = ROOT / "data/eval/qa_contexts_v1_unitfix_AB.jsonl"
MULT = {"원": 1, "천원": 1e3, "만원": 1e4, "백만원": 1e6, "천만원": 1e7, "억원": 1e8, "십억원": 1e9, "조원": 1e12}
CELL = re.compile(r"^\s*(\(?[-−△]?)(\d{1,3}(?:,\d{3})+|\d{1,3}(?:,\d{3})*\.\d+)(\)?)\s*$")


def krw_words(v):
    neg, a = v < 0, abs(round(v))
    jo, r = divmod(a, 10**12)
    eok, r = divmod(r, 10**8)
    man = r // 10**4
    parts = [f"{jo:,}조" if jo else "", f"{eok:,}억" if eok else "", f"{man:,}만" if man else ""]
    s = " ".join(p for p in parts if p)
    s = (s + "원") if s else f"{a:,}원"
    return ("-" if neg else "") + s


def normalise(text, mode):
    unit, out = None, []
    for line in text.split("\n"):
        m = re.match(r"^\(단위:\s*([^)]+)\)", line.strip())
        if m:
            unit = m.group(1).strip()
            out.append(line)
            continue
        if line.startswith("|") and unit in MULT:
            cells = line.split("|")
            for i, c in enumerate(cells):
                mm = CELL.match(c)
                if not mm:
                    continue
                neg = bool(re.search(r"[(−△-]", mm.group(1)))
                raw = mm.group(2)
                if mode == "s1_unitcell":
                    cells[i] = f" {mm.group(1)}{raw}{mm.group(3)}{unit} "
                else:
                    v = float(raw.replace(",", "")) * MULT[unit] * (-1 if neg else 1)
                    cells[i] = f" {krw_words(v)} "
            line = "|".join(cells)
        out.append(line)
    return "\n".join(out)


def generate():
    import numeric_qa as nq
    from vllm import LLM, SamplingParams
    its = nq.items("dev")
    ctx = {c["qid"]: c for c in map(json.loads, open(CTX, encoding="utf-8"))}
    llm = LLM(nq.MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    tok = llm.get_tokenizer()

    def trim(chunks, budget=5600):
        out, used = [], 0
        for c in chunks:
            ids = tok.encode(c)
            if used + len(ids) > budget:
                c = tok.decode(ids[: max(0, budget - used)])
            out.append(c)
            used += min(len(ids), budget - used)
            if used >= budget:
                break
        return out
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    res = {}
    for mode in ("s1_unitcell", "s1_krw"):
        msgs = [[{"role": "system", "content": "You are EXAONE model from LG AI Research, a helpful assistant."},
                 {"role": "user", "content": nq.prompt_s1(x["question"], trim([normalise(c, mode) for c in ctx[x["qid"]]["chunks"]]))}]
                for x in its]
        res[mode] = [o.outputs[0].text for o in llm.chat(msgs, sp, use_tqdm=False)]
    with open(M / "qa_norm_raw_dev.jsonl", "w", encoding="utf-8") as f:
        for i, x in enumerate(its):
            f.write(json.dumps({"qid": x["qid"], **{m: res[m][i] for m in res}}, ensure_ascii=False) + "\n")
    print("done", len(its))


def key_of(out):
    import numeric_qa as nq
    from finsight.numbers import parse_krw
    j = nq.parse_json(out)
    if j is None:
        return None
    kv = j.get("key_value")
    if isinstance(kv, (int, float)):
        return float(kv)
    if isinstance(kv, str) and kv.strip().lower() not in ("null", "none", ""):
        m = re.search(r"[△▲\-−]?\s*\d[\d,\.]*\s*(?:조|억|만|원)[\d,\.\s조억만원]*", kv)
        if m:
            return parse_krw(m.group(0).replace(" ", "").replace("−", "-"))
        m = re.search(r"[△▲\-−]?\s*\d[\d,]*(?:\.\d+)?", kv)
        if m:
            v = float(re.sub(r"[^\d.]", "", m.group(0)))
            return -v if re.match(r"\s*[△▲\-−]", m.group(0)) else v
    return None


def grade():
    from numeric_qa_unitfree import ok
    items = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8"))}
    raw = [json.loads(l) for l in open(M / "qa_norm_raw_dev.jsonl", encoding="utf-8")]
    base = {r["qid"]: r for r in map(json.loads, open(M / "qa_rows_dev_unitfix_AB.jsonl", encoding="utf-8"))}
    out = {}
    num = [r for r in raw if items[r["qid"]]["type"] != 5]
    una = [r for r in raw if items[r["qid"]]["type"] == 5]
    rows = {"s1 (AB corpus, as numeric_qa)": [base[r["qid"]]["s1_value"] for r in num]}
    for m in ("s1_unitcell", "s1_krw"):
        rows[m] = [key_of(r[m]) for r in num]
    for name, vals in rows.items():
        xs = [items[r["qid"]] for r in num]
        st = sum(ok(v, x, False) for v, x in zip(vals, xs))
        uf = sum(ok(v, x, True) for v, x in zip(vals, xs))
        ans = sum(v is not None for v in vals)
        out[name] = {"n": len(num), "answered": ans, "strict": st, "unitfree": uf, "scale_only": uf - st, "wrong_number": ans - uf,
                     "by_type_strict": {t: sum(ok(v, x, False) for v, x in zip(vals, xs) if x["type"] == t) for t in (1, 2, 3)},
                     "by_type_n": {t: sum(1 for x in xs if x["type"] == t) for t in (1, 2, 3)}}
    for m in ("s1_unitcell", "s1_krw"):
        out[m]["unanswerable_refused"] = sum(key_of(r[m]) is None for r in una)
    out["n_unanswerable"] = len(una)
    (M / "qa_norm_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"generate": generate, "grade": grade}[sys.argv[1]]()
