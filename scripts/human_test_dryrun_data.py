"""Dry-run input for scripts/human_test_run.sh --dryrun: own dev items in the human-test schema (no human item is used).
  evalset v1 dev (50: types 1-5)  -> numeric items get num_group '6계정 안'
  dev_ext20 (20 numeric, dev only) -> '계정 확장' / 'API 밖' so every numeric group of the human test is exercised
One narrative item is tagged authoring='원문 확인 후 작성' only to exercise that breakdown path.
Usage: .venv/bin/python scripts/human_test_dryrun_data.py outputs/dryrun/dev_as_human.jsonl"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(out):
    v1 = [x for x in map(json.loads, open(ROOT / "data/eval/evalset_v1.jsonl", encoding="utf-8")) if x["split"] == "dev"]
    ext = [json.loads(l) for l in open(ROOT / "data/eval/dev_ext20.jsonl", encoding="utf-8")]
    items, tagged = [], False
    for x in v1 + ext:
        t = x["type"]
        grp = x.get("group", "6계정 안" if t in (1, 2, 3) and x.get("answer_value") is not None else "")
        grp = "계정 확장" if grp.startswith("계정 확장") else grp
        auth = "원문 보기 전 작성"
        if t == 4 and not tagged:
            auth, tagged = "원문 확인 후 작성", True
        items.append({"qid": x["qid"], "type": t, "question": x["question"], "corp": x["corp"], "fiscal_year": x["fiscal_year"],
                      "gold_chunk_ids": x["gold_chunk_ids"], "answer_text": str(x.get("answer_value") or ""),
                      "answer_value": x.get("answer_value"), "answer_alt": x.get("answer_alt"), "answer_unit": x.get("answer_unit"),
                      "num_group": grp or "미기재", "in_6_accounts": grp == "6계정 안", "writer": x.get("origin", "dev"),
                      "authoring": auth, "generated_by": x.get("generated_by"), "origin": x.get("origin"), "split": "dryrun",
                      "notes": "", "review": {"status": "dryrun", "history": []}})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(items), dict(Counter(x["type"] for x in items)), dict(Counter(x["num_group"] for x in items)))


if __name__ == "__main__":
    main(sys.argv[1])
