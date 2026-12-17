"""H5 sensitivity (post-hoc, 12/15): the 12/7 rule grades 단일 items by the key value only. With the OpenDART condition the
key value of a growth-rate question is the change in KRW, so a correct "-26.57%" in the answer text is marked wrong.
Here every condition is re-read with the same wider rule: a 단일 item is also correct if the key is among the amounts
in the answer text (absolute value). Flips are listed for reading by hand. The headline (38/70) is not changed.
-> outputs/midterm/addenda/grading_check.json
Usage: .venv/bin/python scripts/addenda_grading_check.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import human_test_numeric_key as h  # noqa: E402

HT = ROOT / "outputs/midterm/human_test"


def main():
    key = h.load_key()
    raw = {r["qid"]: r for r in map(json.loads, open(HT / "numeric_raw.jsonl", encoding="utf-8"))}
    per = json.loads((HT / "numeric_key.json").read_text())["items"]
    out = {}
    for c in per["human-001"]["score"]:
        fl = []
        for q, k in key.items():
            if per[q]["score"][c] or k["mode"] != "단일":
                continue
            _, t = h.finals(raw[q])[c]
            if any(h.close_any(p, abs(k["values"][0]), q) for p in h.text_numbers(t)):
                fl.append({"qid": q, "key": k["values"][0], "text": t[:300]})
        base = sum(p["score"][c] for p in per.values())
        out[c] = {"rule_12_7": base, "with_text": base + len(fl), "flips": fl}
        print(c, base, "->", base + len(fl))
        for f in fl:
            print("   ", f["qid"], f["key"], "|", f["text"])
    (ROOT / "outputs/midterm/addenda/grading_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
