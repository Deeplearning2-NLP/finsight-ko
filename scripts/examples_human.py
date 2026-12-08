"""Presentation examples from the human test (12/8, post-hoc). Reads ONLY the stored rankings of the 12/6 run
(outputs/midterm/human_test/rankings.json), the locked items and the corpus; nothing is re-run.
Usage: .venv/bin/python scripts/examples_human.py -> docs/final/examples_human.md"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QIDS = ["human-056", "human-067", "human-060"]
SYS = [("공개 KURE + RRF + 필터", False), ("미세조정 KURE + RRF + 필터", False), ("+ KLUE-RoBERTa 재정렬기", True)]


def one(t, n):
    t = " ".join(str(t).split())
    return t[:n] + ("…" if len(t) > n else "")


def main():
    R = json.loads((ROOT / "outputs/midterm/human_test/rankings.json").read_text())
    pos = {q: i for i, q in enumerate(R["qids"])}
    its = {x["qid"]: x for x in map(json.loads, open(ROOT / "data/eval/human_test_v1.jsonl", encoding="utf-8"))}
    c = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id")
    meta = lambda cid: f"{c.at[cid, 'corp_name']} · {c.at[cid, 'fiscal_year']} · {c.at[cid, 'section_path']}"  # noqa: E731
    L = ["# 발표 예문 3개 (사람 작성 새 test, 사후 분석)", "",
         "12/6 한 번 실행에서 저장한 순위(`outputs/midterm/human_test/rankings.json`)만 읽었다. 모델은 다시 돌리지 않았다. "
         "문항은 팀이 오류 50건 시트에서 발표 예문 후보로 표시한 것 중 3개다. 만든 스크립트: `scripts/examples_human.py`.", ""]
    for q in QIDS:
        x, i = its[q], pos[q]
        gold = x["gold_chunk_ids"]
        L += [f"## {q} ({x['type'] and {1: '단일 수치', 2: '연도 비교', 3: '기업 비교', 4: '서술 요약'}[x['type']]})", "",
              f"- **질문:** {x['question']}", f"- **정답:** {x['answer_text']}",
              f"- **정답 근거 청크** (`{gold[0]}`, {meta(gold[0])}{', 외 ' + str(len(gold) - 1) + '개' if len(gold) > 1 else ''}): {one(c.at[gold[0], 'text'], 200)}", "",
              "| 시스템 | 1위 청크 (회사 · 연도 · 섹션) | 1위 청크 앞 150자 | 정답 top-5 |", "|---|---|---|---|"]
        for s, _ in SYS:
            rk = R["rankings"][s][i]
            hit = "포함" if set(rk[:5]) & set(gold) else "없음"
            L.append(f"| {s} | `{rk[0]}` {meta(rk[0])} | {one(c.at[rk[0], 'text'], 150).replace('|', '/')} | {hit} |")
        L.append("")
    (ROOT / "docs/final/examples_human.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
