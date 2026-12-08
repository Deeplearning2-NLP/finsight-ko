"""Human test lock (12/5): sha256 of the item file, protocol, eval script, run script, report script and the model
checkpoints / precomputed embeddings the run reads. Recorded in docs/human_test_lock.sha256 and quoted in the protocol's
"잠금" section (between the LOCK markers). The protocol hash is taken over the file WITHOUT that section, so writing the
hashes into it does not change its own hash. scripts/human_test_run.sh calls `verify` first and stops on any mismatch.
Usage: .venv/bin/python scripts/human_test_lock.py record   |   .venv/bin/python scripts/human_test_lock.py verify"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/human_test_lock.sha256"
PROTOCOL = ROOT / "docs/human_test_protocol.md"
BEGIN, END = "<!-- LOCK BEGIN -->", "<!-- LOCK END -->"
HF = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"
FILES = ["data/eval/human_test_v1.jsonl", "docs/human_test_protocol.md", "scripts/human_test_eval.py", "scripts/human_test_run.sh",
         "scripts/human_test_report.py", "scripts/human_test_lock.py", "scripts/numeric_qa.py", "scripts/numeric_qa_v2.py",
         "scripts/eval_v2.py", "data/processed/corpus_a.jsonl", "data/processed/corpus_a_unitfix_AB.jsonl",
         "data/processed/financials_a.csv", "outputs/midterm/selection_v2.json",
         # 12/6 re-lock (section 3a): stored-set comparisons, read by the report
         "scripts/three_set_pairs.py", "outputs/midterm/three_set_pairs.json", "scripts/eval_corpus_a_diagnostics.py"]
M = "outputs/midterm"
MODELS = {"미세조정 KURE (M3 hard, seed 42)": f"{M}/kure-m-hard", "KLUE-RoBERTa 재정렬기": f"{M}/reranker-klue",
          "bge 재정렬기 미세조정": f"{M}/reranker-bge", "M3 hard 코퍼스 임베딩": f"{M}/emb_m_hard.npy",
          "공개 KURE 코퍼스 임베딩": "outputs/proposal/emb_kure_base.npy",
          "공개 KURE (nlpai-lab/KURE-v1)": "hf:models--nlpai-lab--KURE-v1",
          "EXAONE-3.5-7.8B-Instruct": "hf:models--LGAI-EXAONE--EXAONE-3.5-7.8B-Instruct",
          "bge 재정렬기 학습 없음 (BAAI/bge-reranker-v2-m3)": "hf:models--BAAI--bge-reranker-v2-m3"}


def path_of(p):
    if p.startswith("hf:"):
        d = HF / p[3:]
        return d / "snapshots" / (d / "refs/main").read_text().strip()  # the revision transformers loads
    return ROOT / p


def sha_file(f, strip_lock=False):
    h = hashlib.sha256()
    if strip_lock:
        h.update(re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), "", f.read_text(encoding="utf-8"), flags=re.S).encode())
        return h.hexdigest()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sha_any(p):
    """file -> sha256; directory -> sha256 over 'relative path  sha256' lines of every file (symlinks resolved)."""
    if p.is_file():
        return sha_file(p, strip_lock=(p == PROTOCOL))
    lines = [f"{f.relative_to(p)}  {sha_file(f.resolve())}" for f in sorted(p.rglob("*")) if f.is_file() or (f.is_symlink() and f.resolve().is_file())]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def compute():
    out = {}
    for f in FILES:
        out[f] = sha_any(ROOT / f)
    for name, p in MODELS.items():
        out[f"{name} :: {path_of(p).relative_to(HF) if p.startswith('hf:') else p}"] = sha_any(path_of(p))
    return out


def record():
    h = compute()
    MANIFEST.write_text("".join(f"{v}  {k}\n" for k, v in h.items()), encoding="utf-8")
    print(json.dumps(h, ensure_ascii=False, indent=1))


def verify():
    want = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        v, k = line.split("  ", 1)
        want[k] = v
    got = compute()
    bad = [k for k in want if got.get(k) != want[k]] + [k for k in got if k not in want]
    if bad:
        sys.exit("잠금 해시 불일치 — 실행 중단:\n" + "\n".join(f"  {k}" for k in bad))
    print(f"lock ok ({len(want)} entries)")


if __name__ == "__main__":
    {"record": record, "verify": verify}[sys.argv[1]]()
