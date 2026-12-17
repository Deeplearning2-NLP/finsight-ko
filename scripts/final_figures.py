"""Figures for the final report / slides, from SAVED outputs only (no model is run here).
Style follows the course readability guide: final width (16 cm or 8 cm), Korean font, 9-10 pt text, names not codes,
baseline grey, one accent colour (Okabe-Ito), values and 95% intervals written on the figure, PNG 300 dpi + PDF.
Usage: python scripts/final_figures.py -> docs/final/fig_*.png|pdf, docs/final/fig_numbers.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
M = ROOT / "outputs/midterm"
OUT = Path(os.environ.get("FINSIGHT_FIG_OUT", ROOT / "docs/final"))  # dry-run: outputs/dryrun/figures
OUT.mkdir(parents=True, exist_ok=True)

import koreanize_matplotlib  # noqa: E402,F401
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 12/17 report guide section 6: every text 9 pt, Korean font named explicitly, width 16 cm or 8 cm exactly (no bbox crop)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "axes.unicode_minus": True, "axes.spines.top": False, "axes.spines.right": False})
# 12/8: true minus sign (U+2212) for the report. NanumGothic has no U+2212, so DejaVu Sans is the per-glyph fallback
# (matplotlib >= 3.6 font fallback); every other character stays NanumGothic.
plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
import re  # noqa: E402
from matplotlib.text import Text  # noqa: E402

_set_text = Text.set_text
_MINUS = re.compile(r"(?:(?<=^)|(?<=[\s\[(,]))-(?=\d)|(?<= )-(?= )")  # "-1.3", "[-2.2", " - " (subtraction)


def _true_minus(self, s):
    return _set_text(self, _MINUS.sub("\u2212", s) if isinstance(s, str) else s)


Text.set_text = _true_minus
CM = 1 / 2.54
GREY, BLUE, ORANGE, GREEN, SKY = "#999999", "#0072B2", "#E69F00", "#009E73", "#56B4E9"
FS = 9
NUM = {}
FULL, HALF = 16 * CM, 8 * CM


def save(fig, name):
    """Fixed size (16 or 8 cm wide): tight_layout inside the figure, no bbox crop, so the printed width is exact."""
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def pct(x):
    return 100 * x


def ci_text(d, ci):
    return f"{pct(d):+.1f}  [{pct(ci[0]):+.1f}, {pct(ci[1]):+.1f}]"


def fig_gain():
    """Fine-tuned minus public KURE, R@5, same pipeline, first test use of each set."""
    fdb = json.load(open(M / "eval_test_final.json"))["paired"]
    v1 = json.load(open(M / "eval_evalset_v1_test.json"))["paired_vs_public"]
    get_f = {e["b"].split(" | ")[1]: e["R@5"] for e in fdb if e["a"].startswith("KURE-v1 공개") and e["b"].startswith("M3 hard")}
    get_v = {e["b"].split(" | ")[1]: e["R@5"] for e in v1 if e["b"].startswith("M3 hard")}
    rows = [("FinDartBench test 1,947문항\ndense", get_f["dense"]["diff"], get_f["dense"]["cluster_bootstrap"]["ci95"]),
            ("FinDartBench test 1,947문항\nRRF + 필터", get_f["RRF+filter"]["diff"], get_f["RRF+filter"]["cluster_bootstrap"]["ci95"]),
            ("자체 평가셋 test 134문항\ndense", get_v["dense"]["diff"], get_v["dense"]["bootstrap"]["ci95"]),
            ("자체 평가셋 test 134문항\nRRF + 필터", get_v["RRF+filter"]["diff"], get_v["RRF+filter"]["bootstrap"]["ci95"])]
    ht = Path(os.environ.get("FINSIGHT_HT_OUT", M / "human_test")) / "retrieval.json"
    if ht.exists():
        p = next(e for e in json.load(open(ht))["paired"] if e["a"] == "공개 KURE + RRF + 필터" and e["b"] == "미세조정 KURE + RRF + 필터")
        nh = json.load(open(ht))["n_items_with_gold"]
        rows.append((f"사람 작성 test {nh}문항\nRRF + 필터", p["R@5"]["diff"], p["R@5"]["ci95"]))
    NUM["gain_R5"] = [{"label": r[0].replace("\n", " "), "diff": r[1], "ci95": r[2]} for r in rows]
    fig, ax = plt.subplots(figsize=(FULL, 7.0 * CM))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, ci) in zip(y, rows):
        c = BLUE if ci[0] > 0 else GREY
        ax.plot([pct(ci[0]), pct(ci[1])], [yi, yi], color=c, lw=2)
        ax.plot(pct(d), yi, "o", color=c, ms=6)
        ax.text(pct(ci[1]) + 0.6, yi, ci_text(d, ci), va="center", fontsize=FS, color=c)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("R@5 차이 (%p), 파인튜닝 KURE − 공개 KURE\n점 = 차이, 선 = 95% bootstrap 구간")
    ax.set_ylabel("평가셋 · 검색 조건")
    ax.set_xlim(-6, 38)
    save(fig, "fig_main_gain")


def fig_subgroup():
    a = json.load(open(M / "analysis_13w.json"))["diff_in_diff_R@5"]["dense"]
    rows = [("연도 있음", a["year"]["gain_with"], a["year"]["n_with"]), ("연도 없음", a["year"]["gain_without"], a["year"]["n_without"]),
            ("회사 있음", a["company"]["gain_with"], a["company"]["n_with"]), ("회사 없음", a["company"]["gain_without"], a["company"]["n_without"])]
    cis = {"연도 있음": a["year"]["ci95_with"], "연도 없음": a["year"]["ci95_without"],
           "회사 있음": a["company"]["ci95_with"], "회사 없음": a["company"]["ci95_without"]}
    NUM["subgroup_dense"] = {"rows": rows, "ci": cis, "did_year": a["year"], "did_company": a["company"]}
    fig, ax = plt.subplots(figsize=(HALF, 7.2 * CM))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, n) in zip(y, rows):
        ci = cis[lab]
        c = BLUE if ci[0] > 0 else GREY
        ax.plot([pct(ci[0]), pct(ci[1])], [yi, yi], color=c, lw=2)
        ax.plot(pct(d), yi, "o", color=c, ms=5)
        ax.text(pct(ci[1]) + 0.8, yi, f"{pct(d):+.1f}", va="center", fontsize=FS, color=c)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]}\n({r[2]:,})" for r in rows])
    ax.set_xlim(-7, 21)
    ax.set_xlabel("R@5 차이 (%p), dense\n파인튜닝 KURE − 공개 KURE")
    ax.set_ylabel("질문 집단 (문항 수)")
    ax.set_title(f"FinDartBench test 1,947문항\n차이의 차이: 연도 {pct(a['year']['diff_in_diff']):+.1f} [{pct(a['year']['ci95'][0]):+.1f}, {pct(a['year']['ci95'][1]):+.1f}]\n"
                 f"회사 {pct(a['company']['diff_in_diff']):+.1f} [{pct(a['company']['ci95'][0]):+.1f}, {pct(a['company']['ci95'][1]):+.1f}]")
    save(fig, "fig_subgroup")


def fig_numeric():
    q = json.load(open(M / "qa_unitfree.json"))["test"]
    n = q["n"]
    names = [("LLM 단독", "s0"), ("RAG", "s1"), ("RAG +\nOpenDART", "s2")]
    st = [q[s]["strict"] / n for _, s in names]
    uf = [q[s]["unitfree"] / n for _, s in names]
    NUM["numeric_test"] = {"n": n, "strict": st, "unitfree": uf}
    fig, ax = plt.subplots(figsize=(HALF, 6.4 * CM))
    x = np.arange(3)
    w = 0.38
    b1 = ax.bar(x - w / 2, [pct(v) for v in st], w, color=[GREY, GREY, BLUE], label="정답 (±0.5%)")
    b2 = ax.bar(x + w / 2, [pct(v) for v in uf], w, color=[GREY, GREY, BLUE], alpha=0.45, hatch="//", label="자릿수 무시 정답")
    for bars, vals in ((b1, st), (b2, uf)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, pct(v) + 1.5, f"{pct(v):.1f}", ha="center", fontsize=FS)
    ax.set_xticks(x)
    ax.set_xticklabels([a for a, _ in names])
    ax.set_xlabel("답변 방식")
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("수치 정답률 (%)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"자체 평가셋 test 수치 {n}문항")
    save(fig, "fig_numeric")


def fig_reranker():
    r = json.load(open(M / "eval_evalset_v1_test.json"))["results"]
    rows = [("리랭킹 없음", r["M3 hard (dev 선택) | RRF+filter"]["R@5"], GREY),
            ("bge 리랭커 (학습 없음)", r["M3 hard (dev 선택) | RRF+filter+bge-zero"]["R@5"], GREY),
            ("KLUE-RoBERTa 리랭커", r["M3 hard (dev 선택) | RRF+filter+klue-ft"]["R@5"], ORANGE),
            ("bge 리랭커 (파인튜닝)", r["M3 hard (dev 선택) | RRF+filter+bge-ft"]["R@5"], BLUE)]
    NUM["reranker_v1_test"] = rows
    fig, ax = plt.subplots(figsize=(HALF, 6.6 * CM))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [v for _, v, _ in rows], color=[c for *_, c in rows], height=0.6)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 0.015, yi, f"{v:.3f}", va="center", fontsize=FS)
    ax.set_yticks(y)
    ax.set_yticklabels([a for a, _, _ in rows])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("R@5 (0–1)\n자체 평가셋 test 134문항\n검색: 파인튜닝 KURE + RRF + 필터", loc="right", multialignment="right")
    ax.set_ylabel("리랭커")
    save(fig, "fig_reranker")


def fig_reranker_split():
    """12/17: reranking effect (untrained bge - none) vs training effect (trained - untrained bge), R@5, three sets.
    Post-hoc table H2 (scripts/addenda_h1_h2.py, bootstrap 1,000, seed 42; FinDartBench over 68 gold contexts)."""
    f = M / "addenda/h2.json"
    if not f.exists():
        return
    h2 = json.load(open(f))
    sets = [("사람 작성 test 90문항", "사람 test 90"), ("자체 평가셋 test 134문항", "자체 test 134"), ("FinDartBench test 1,947문항", "FinDartBench test 1,947")]
    eff = [("리랭킹 효과: bge 리랭커 (학습 없음) − 리랭킹 없음", "리랭킹 효과: bge(학습 없음) − 리랭킹 없음", GREY, "o"),
           ("학습 효과: KLUE-RoBERTa 리랭커 − bge 리랭커 (학습 없음)", "학습 효과: KLUE(학습) − bge(학습 없음)", ORANGE, "s"),
           ("학습 효과: bge 리랭커 (파인튜닝) − bge 리랭커 (학습 없음)", "학습 효과: bge 파인튜닝 − bge(학습 없음)", BLUE, "D")]
    NUM["reranker_split_R5"] = {s: {e: h2[k][ek]["R@5"] for e, ek, *_ in eff} for s, k in sets}
    fig, ax = plt.subplots(figsize=(FULL, 10.5 * CM))
    yt, ylab, y0 = [], [], 0
    for si, (sname, sk) in enumerate(sets):
        for ei, (ename, ek, col, mk) in enumerate(eff):
            yi = -(si * 4 + ei)
            e = h2[sk][ek]["R@5"]
            lo, hi = e["ci95"]
            filled = lo > 0 or hi < 0
            ax.plot([pct(lo), pct(hi)], [yi, yi], color=col, lw=2)
            ax.plot(pct(e["diff"]), yi, mk, color=col, ms=6, mfc=col if filled else "white", mew=1.5,
                    label=ename if si == 0 else None)
            ax.text(pct(hi) + 0.8, yi, ci_text(e["diff"], e["ci95"]), va="center", fontsize=FS, color="black")
        yt.append(-(si * 4 + 1))
        ylab.append(sname.replace(" test", " test\n"))
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(yt)
    ax.set_yticklabels(ylab)
    ax.set_ylim(-10.6, 0.6)
    ax.set_xlim(-8, 46)
    ax.set_xlabel("R@5 차이 (%p)  ·  점 = 차이, 선 = 95% bootstrap 구간, 빈 점 = 구간이 0을 포함")
    ax.set_ylabel("평가셋")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, frameon=False, handlelength=1.2, borderaxespad=0.2)
    save(fig, "fig_reranker_split")


def fig_g3():
    f = M / "g3_dev.json"
    if not f.exists():
        return
    s = json.load(open(f))["seed_mean_min_max"]
    groups = [("전체 4,646쌍", "full"), ("규칙 필터", "f_rule"), ("같은 수 무작위", "r_rule"), ("규칙 + LLM 판정", "f_judge"), ("같은 수 무작위 ", "r_judge")]
    rows = [(lab, s.get(f"fdb_dev | {k} | dense")) for lab, k in groups if s.get(f"fdb_dev | {k} | dense")]
    NUM["g3"] = {lab: v for lab, v in rows}
    fig, ax = plt.subplots(figsize=(HALF, 6.6 * CM))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        mean, lo, hi = v["MRR@10"]
        c = BLUE if lab.startswith(("규칙", "규칙 +")) else GREY
        ax.plot([lo, hi], [yi, yi], color=c, lw=2)
        ax.plot(mean, yi, "o", color=c, ms=5)
        ax.text(hi + 0.002, yi, f"{mean:.3f}", va="center", fontsize=FS)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0.475, 0.515)
    ax.set_xlabel("MRR@10 (0–1), 파인튜닝 KURE dense\nFinDartBench dev 672문항\n점 = seed 3개 평균, 선 = 최소–최대", loc="right", multialignment="right")
    ax.set_ylabel("학습 쌍 구성")
    save(fig, "fig_g3_filter")


def fig_other_company():
    """Share of questions whose top-1 chunk is from another company, public vs fine-tuned KURE, without / with the
    company-year filter. Stored rankings only (three_set_pairs.json) + the human test analysis rankings if present."""
    st = json.load(open(M / "three_set_pairs.json"))
    sets = [(f"FinDartBench\ntest {st['fdb']['n']:,}문항", st["fdb"]["other_company_top1"]),
            (f"자체 평가셋\ntest {st['own']['n']}문항", st["own"]["other_company_top1"])]
    hs = Path(os.environ.get("FINSIGHT_HT_OUT", M / "human_test")) / "summary_3a.json"
    if hs.exists():
        oc = json.load(open(hs))["other_company_top1"]
        nh = json.load(open(hs.parent / "retrieval.json"))["n_items_with_gold"]
        sets.insert(0, (f"사람 작성\ntest {nh}문항", {"공개 KURE (dense)": oc["공개 KURE (dense, 필터 없음)"],
                                                   "미세조정 KURE (dense)": oc["미세조정 KURE (dense, 필터 없음)"],
                                                   "공개 KURE + RRF + 필터": oc["공개 KURE + RRF + 필터"],
                                                   "미세조정 KURE + RRF + 필터": oc["미세조정 KURE + RRF + 필터"]}))
    NUM["other_company_top1"] = {lab.replace("\n", " "): v for lab, v in sets}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 7.4 * CM), sharey=True)
    x = np.arange(len(sets))
    w = 0.38
    for ax, (title, pub, ft) in zip(axes, (("필터 없음 (dense)", "공개 KURE (dense)", "미세조정 KURE (dense)"),
                                           ("회사·연도 필터 적용 (RRF + 필터)", "공개 KURE + RRF + 필터", "미세조정 KURE + RRF + 필터"))):
        a = [pct(v[pub]) for _, v in sets]
        b = [pct(v[ft]) for _, v in sets]
        ba = ax.bar(x - w / 2, a, w, color=GREY, label="공개 KURE")
        bb = ax.bar(x + w / 2, b, w, color=BLUE, label="파인튜닝 KURE")
        for bars, vals in ((ba, a), (bb, b)):
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=FS)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for lab, _ in sets])
        ax.set_xlabel("평가셋 (문항 수)")
        ax.set_title(title)
    for ax in axes:
        ax.set_ylabel("1위 청크가 다른 회사인\n질문 비율 (%)")
        ax.tick_params(labelleft=True)
    axes[0].set_ylim(0, max(45, max(pct(v[k]) for _, v in sets for k in v) + 8))
    axes[1].legend(frameon=False, loc="upper right")
    save(fig, "fig_other_company")


if __name__ == "__main__":
    fig_gain()
    fig_subgroup()
    fig_numeric()
    fig_reranker()
    fig_reranker_split()
    fig_g3()
    fig_other_company()
    (OUT / "fig_numbers.json").write_text(json.dumps(NUM, ensure_ascii=False, indent=1, default=str))
    print("figures:", sorted(p.name for p in OUT.glob("fig_*.png")))
