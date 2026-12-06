"""Human test report (after retrieval / numeric_grade): writes into FINSIGHT_HT_OUT (default outputs/midterm/human_test/)
  report.md     - one table over three test sets (human test / own test 134 / FinDartBench test 1,947): per system R@5,
                  paired difference vs '공개 KURE + RRF + 필터' and 95% CI; numeric accuracy by source group
                  (6계정 안 / 계정 확장 / API 밖) with the '원문 확인 후 작성' item(s) shown separately; conclusion sentences
                  generated only by the protocol rule (CI lower bound > 0 -> "개선", else "효과 크기 x%p, CI [a, b]로 판단 유보").
  errors50.xlsx - 50 retrieval errors for the team to classify: question, answer, gold ids, each system's top-1 chunk
                  (company / year / section), whether gold is in its top-5, empty 분류 / 메모 columns.
Own test and FinDartBench numbers are read from the stored first-use results (no re-run).
Usage: .venv/bin/python scripts/human_test_report.py"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
M = ROOT / "outputs/midterm"
OUT = Path(os.environ.get("FINSIGHT_HT_OUT", M / "human_test"))
DATA = Path(os.environ.get("FINSIGHT_HT_DATA", ROOT / "data/eval/human_test_v1.jsonl"))
BASE = "공개 KURE + RRF + 필터"
# human-test system -> (own test key, FinDartBench key); paired diffs stored there are vs the public model in the same pipeline
OTHER = {"Kiwi BM25": ("BM25 kiwi_content", None),
         "공개 KURE + RRF + 필터": ("KURE-v1 공개 | RRF+filter", "KURE-v1 공개 | RRF+filter"),
         "미세조정 KURE + RRF + 필터": ("M3 hard (dev 선택) | RRF+filter", "M3 hard | RRF+filter"),
         "+ bge 재정렬기 (학습 없음)": ("M3 hard (dev 선택) | RRF+filter+bge-zero", "M3 hard | RRF+filter+bge-zero"),
         "+ KLUE-RoBERTa 재정렬기": ("M3 hard (dev 선택) | RRF+filter+klue-ft", "M3 hard | RRF+filter+klue-ft"),
         "+ bge 재정렬기 미세조정": ("M3 hard (dev 선택) | RRF+filter+bge-ft", "M3 hard | RRF+filter+bge-ft")}
GROUP = {"6계정 안": "6계정", "계정 확장": "계정 확장", "API 밖": "본문 (API 밖)"}  # display names of the three numeric groups
TYPE = {1: "단일 수치", 2: "연도 비교", 3: "기업 비교", 4: "서술 요약", 5: "답 없는 질문"}


def pp(x):
    return f"{100 * x:+.1f}"


def verdict(name, d, ci, n):
    """Protocol rule (docs/human_test_protocol.md section 3)."""
    if ci[0] > 0:
        return f"{name}: 개선 ({pp(d)}%p, CI [{pp(ci[0])}, {pp(ci[1])}], n = {n})"
    return f"{name}: 효과 크기 {pp(d)}%p, CI [{pp(ci[0])}, {pp(ci[1])}]로 판단 유보 (n = {n})"


def rule_1a(cells):
    """Protocol section 3a (12/6, professor 12/4): over the three test sets' paired differences."""
    if all(d > 0 for d, _ in cells):
        return "일관된 개선" if any(ci[0] > 0 for _, ci in cells) else "개선 경향 (확인하지 못함)"
    return "결론 없음: 평가셋마다 방향이 다름 → 질문 유형(연도·회사 유무)으로 분해"


def fmt(d, ci):
    return f"{pp(d)}%p [{pp(ci[0])}, {pp(ci[1])}]"


def three_set(R, gold, qs, n):
    """Summary table of section 3a; own test / FDB from outputs/midterm/three_set_pairs.json (stored rankings only)."""
    from eval_corpus_a_diagnostics import cluster_bootstrap, hits
    from three_set_pairs import PAIRS, meta_masks
    st = json.load(open(M / "three_set_pairs.json"))
    hy, hc = meta_masks(qs)
    cl = np.arange(n)
    out = {"pairs": {}, "rule_1a": {}}
    lines = ["## 세 평가셋 요약 (프로토콜 3a 규칙, R@5 짝지은 차이 [95% CI])", "",
             f"보고 순서는 연구 순서다: KURE 미세조정 → 추가로 시도한 재정렬기. 대표 모델은 따로 고르지 않는다. "
             f"사람 test는 근거가 있는 {n}문항 전부(뺀 문항 없음).", "",
             f"| 비교 | 사람 작성 새 test ({n}) | LLM 생성 자체 평가셋 test ({st['own']['n']}) | FinDartBench test ({st['fdb']['n']:,}) | 3a 규칙 결론 |",
             "|---|---|---|---|---|"]
    decomp = []
    for name, (a, b) in PAIRS.items():
        ha, hb = hits(R[a], gold, 5), hits(R[b], gold, 5)
        d = hb.astype(float) - ha.astype(float)
        ci = cluster_bootstrap(d, cl)["ci95"]
        sub = {}
        for gname, mask in (("연도", hy), ("회사", hc)):
            for lab, mk in ((f"{gname} 있음", mask), (f"{gname} 없음", ~mask)):
                sub[lab] = {"n": int(mk.sum())} | ({"diff": float(d[mk].mean()), "ci95": cluster_bootstrap(d[mk], cl[mk])["ci95"]} if mk.sum() else {})
        out["pairs"][name] = {"diff": float(d.mean()), "ci95": ci, "discordant": float((ha != hb).mean()), "subgroups": sub}
        cells = [(float(d.mean()), ci), (st["own"]["pairs"][name]["diff"], st["own"]["pairs"][name]["ci95"]),
                 (st["fdb"]["pairs"][name]["diff"], st["fdb"]["pairs"][name]["ci95"])]
        ref = name.startswith("참고")
        verdict_ = "— (참고 행, 규칙 대상 아님)" if ref else rule_1a(cells)
        out["rule_1a"][name] = verdict_
        lines.append(f"| {name} | " + " | ".join(fmt(*c) for c in cells) + f" | {verdict_} |")
        if not ref and verdict_.startswith("결론 없음"):
            decomp.append((name, sub, st["own"]["pairs"][name]["subgroups"], st["fdb"]["pairs"][name]["subgroups"]))
    lines += ["", "- 자체 test·FinDartBench 값은 첫 사용 때 저장한 순위에서 다시 계산했다(`scripts/three_set_pairs.py`, 모델 재실행 없음). "
              "부트스트랩 1,000회(seed 42): 사람 test·자체 test는 문항, FinDartBench는 근거 문맥 68개 단위.",
              "- 3a 규칙: 세 평가셋 모두 (+)이고 하나 이상 CI 하한 > 0 → 일관된 개선 / 모두 (+)인데 CI가 모두 0 포함 → 개선 경향 (확인하지 못함) / "
              "(+)가 아닌 평가셋이 있으면 결론 없이 질문 유형으로 분해."]
    if decomp:
        lines += ["", "### 방향이 다른 비교의 분해 (연도·회사 유무, R@5 차이 [95% CI], n)", "",
                  "| 비교 | 집단 | 사람 test | 자체 test | FinDartBench test |", "|---|---|---|---|---|"]
        for name, h, o, f in decomp:
            for lab in ("연도 있음", "연도 없음", "회사 있음", "회사 없음"):
                cs = []
                for g in (h, o, f):
                    e = g.get(lab, {"n": 0})
                    cs.append(f"{fmt(e['diff'], e['ci95'])}, n = {e['n']}" if e.get("n") else "n = 0")
                lines.append(f"| {name} | {lab} | " + " | ".join(cs) + " |")
    return lines, out


def stored_pair(paired, a, b):
    for e in paired:
        if e["a"] == a and e["b"] == b:
            r = e["R@5"]
            return r["diff"], (r.get("bootstrap") or r.get("cluster_bootstrap"))["ci95"]
    return None


def main():
    from eval_corpus_a_diagnostics import cluster_bootstrap, hits, mcnemar_exact
    import pandas as pd
    its = {x["qid"]: x for x in map(json.loads, open(DATA, encoding="utf-8"))}
    rk = json.load(open(OUT / "rankings.json"))
    qids, R = rk["qids"], rk["rankings"]
    gold = [set(its[q]["gold_chunk_ids"]) for q in qids]
    n = len(qids)
    own = json.load(open(M / "eval_evalset_v1_test.json"))
    fdb = json.load(open(M / "eval_test_final.json"))
    summary, sumj = three_set(R, gold, [its[q]["question"] for q in qids], n)
    # top-1 "other company" share (analysis only): dense without filter and RRF + filter
    corp = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id").corp_name.to_dict()
    from three_set_pairs import other_company_share
    oc = {k: other_company_share(v, gold, corp) for k, v in rk.get("analysis_dense", {}).items()}
    oc.update({k: other_company_share(R[k], gold, corp) for k in ("공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터")})
    sumj["other_company_top1"] = oc
    (OUT / "summary_3a.json").write_text(json.dumps(sumj, ensure_ascii=False, indent=1))
    lines = ["# 사람 test 결과표", "", f"입력: `{DATA.relative_to(ROOT) if DATA.is_relative_to(ROOT) else DATA}`", ""] + summary + [
             "", "1위 청크가 정답과 다른 회사인 비율 (분석용): " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in oc.items()), "",
             "## 시스템별 (R@5 · 공개 KURE + RRF + 필터 대비 짝지은 차이 [95% CI], 셀 단위 규칙)", "",
             f"| 시스템 | 사람 test (n = {n}) | 자체 test ({own['n_items']}) | FinDartBench test ({fdb['n']}) |", "|---|---|---|---|"]
    base_h = hits(R[BASE], gold, 5)
    concl = []
    for name in R:
        h = hits(R[name], gold, 5)
        cell = f"{h.mean():.3f}"
        if name != BASE:
            d = h.astype(float) - base_h.astype(float)
            ci = cluster_bootstrap(d, np.arange(n))["ci95"]
            p = mcnemar_exact(base_h, h)["p"]
            cell += f" · {pp(d.mean())}%p [{pp(ci[0])}, {pp(ci[1])}] (McNemar p = {p:.3g})"
            concl.append(verdict(f"{name} − {BASE}", d.mean(), ci, n))
        cells = [cell]
        for res, paired, key in ((own, own["paired_vs_public"], OTHER.get(name, (None, None))[0]),
                                 (fdb, fdb["paired"], OTHER.get(name, (None, None))[1])):
            if not key or key not in res["results"]:
                cells.append("—")
                continue
            c = f"{res['results'][key]['R@5']:.3f}"
            pub = key.replace("M3 hard (dev 선택)", "KURE-v1 공개").replace("M3 hard", "KURE-v1 공개")
            sp = stored_pair(paired, pub, key) if pub != key else None
            if sp:
                c += f" · {pp(sp[0])}%p [{pp(sp[1][0])}, {pp(sp[1][1])}]" + ("" if pub == "KURE-v1 공개 | RRF+filter" else " (공개 + 같은 재정렬기 대비)")
            cells.append(c)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "- 자체 test·FinDartBench는 첫 사용 때 저장한 결과다(재실행 없음). 재정렬기 행의 짝지은 차이는 같은 재정렬기를 얹은 공개 모델 대비다.",
              "- 사람 test 짝지은 차이: 문항 부트스트랩 1,000회(seed 42), McNemar 정확 검정.", "", "### 셀 단위 결론 (프로토콜 3절 규칙 그대로)", ""]
    lines += [f"- {c}" for c in concl]
    # numeric
    num = json.load(open(OUT / "numeric.json")) if (OUT / "numeric.json").exists() else {}
    if num:
        cols = ["LLM 단독", "RAG", "검색 RAG (단위 수정 근거, 보조)", "RAG + OpenDART (중간 방식)", "RAG + OpenDART (12/2 개선, 주 결과)"]
        lines += ["", "## 수치 (정답 수 / n)", "", "| 묶음 | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for g, v in num.items():
            if isinstance(v, dict) and "n" in v and "RAG" in v and isinstance(v["RAG"], dict):
                lines.append(f"| {GROUP.get(g, g)} | {v['n']} | " + " | ".join(f"{v[c]['정답']}" if c in v else "—" for c in cols) + " |")
        if "답 없는 질문 거절" in num:
            lines += ["", "답 없는 질문 거절: " + ", ".join(f"{k} {v}" for k, v in num["답 없는 질문 거절"].items())]
        if "원문 확인 후 작성" in num:
            lines += ["", "'원문 확인 후 작성' 문항 (따로 표시): " + json.dumps(num["원문 확인 후 작성"], ensure_ascii=False)]
    post = [q for q, x in its.items() if x.get("authoring") == "원문 확인 후 작성"]
    if post:
        lines += ["", "## '원문 확인 후 작성' 문항 (따로 표시)", ""]
        for q in post:
            row = [f"{name}: top-5 {'포함' if q in qids and set(R[name][qids.index(q)][:5]) & set(its[q]['gold_chunk_ids']) else '없음'}" for name in R]
            lines.append(f"- {q} ({TYPE[its[q]['type']]}): " + " / ".join(row))
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # errors50.xlsx
    meta = pd.read_json(ROOT / "data/processed/corpus_a.jsonl", lines=True, dtype={"chunk_id": str}).set_index("chunk_id")
    main_sys = "미세조정 KURE + RRF + 필터"
    order = [main_sys, "v2 최종"] + [s for s in R if s not in (main_sys, "v2 최종")]
    picked = []
    for s in order:
        miss = [q for i, q in enumerate(qids) if not set(R[s][i][:5]) & gold[i] and q not in picked]
        random.Random(42).shuffle(miss)
        picked += miss[:50 - len(picked)]
        if len(picked) >= 50:
            break
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "오류"
    systems = list(R)
    ws.append(["번호", "qid", "유형", "작성 방식", "질문", "정답", "정답 근거 ID"]
              + [f"{s} · {k}" for s in systems for k in ("1위 청크", "회사·연도·섹션", "정답 top-5")] + ["분류", "메모"])
    for c in ws[1]:
        c.font = Font(bold=True)
    for k, q in enumerate(picked, 1):
        i, x = qids.index(q), its[q]
        row = [k, q, TYPE[x["type"]], x.get("authoring", ""), x["question"], x.get("answer_text", ""), "; ".join(x["gold_chunk_ids"])]
        for s in systems:
            top = R[s][i][0] if R[s][i] else ""
            m = meta.loc[top] if top in meta.index else None
            row += [top, f"{m.corp_name} · {m.fiscal_year} · {m.section_path}" if m is not None else "",
                    "Y" if set(R[s][i][:5]) & gold[i] else "N"]
        ws.append(row + ["", ""])
    fill = PatternFill("solid", fgColor="FFF2CC")
    nc = ws.max_column
    for r in ws.iter_rows(min_row=2):
        for c in r:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        r[nc - 2].fill = r[nc - 1].fill = fill
    ws.freeze_panes = "F2"
    info = wb.create_sheet("작성법")
    for t in [f"오류 {len(picked)}건: '{main_sys}'가 top-5에서 정답 근거를 놓친 문항을 먼저(seed 42로 섞어) 뽑고, 모자라면 'v2 최종', 그다음 다른 시스템의 오류로 채웠다.",
              "분류 칸 예시: 회사 혼동 / 연도 혼동 / 섹션 혼동(같은 회사·연도 다른 표) / 정답 청크 경쟁(같은 숫자가 여러 청크) / 질문 해석 / 근거 라벨 문제 / 기타.",
              "노란 칸(분류, 메모)만 채운다. 정답·근거는 고치지 않는다(잠금 후)."]:
        info.append([t])
    wb.save(OUT / "errors50.xlsx")
    print(f"report.md, errors50.xlsx ({len(picked)} rows) -> {OUT}")


if __name__ == "__main__":
    main()
