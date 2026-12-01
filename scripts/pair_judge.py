"""G3: LLM judge for M1 training pairs (EXAONE-3.5-7.8B, the answer LLM; not the generator Qwen).
Label each (question, positive chunk) as 답가능 / 모호 / 오류 with the team's review criteria; agreement with the
99 consensus-reviewed pairs is measured in scripts/pair_filter_select.py.
Usage: CUDA_VISIBLE_DEVICES=0 /mnt/urp_jwl_shared/bk/vllm-venv/bin/python scripts/pair_judge.py
Output: outputs/midterm/pair_judge.jsonl (pair_id, label, reason)"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
PROMPT = """다음은 검색 모델 학습용 (질문, 정답 문단) 쌍이다. 문단만 읽고 질문에 하나의 답을 분명히 할 수 있는지 판정하라.
- 답가능: 문단만으로 질문에 하나의 답이 분명하다.
- 모호: 답 후보가 여럿이거나 질문 범위가 불분명하다. 표의 열·연도 머리글이나 금액 단위가 없어 값을 특정할 수 없다. 어느 회사·보고서에도 해당되는 일반 질문이다.
- 오류: 문단으로 답할 수 없다. 질문의 전제·숫자·단위가 문단과 다르다. 질문 문장이 깨졌다(다른 언어가 섞임 등).
질문에 회사명이나 연도가 빠진 것은 일부러 만든 형식이므로 그것만으로는 오류가 아니다. 단, 회사·연도가 모두 없고 일반적인 내용이면 모호다.

질문: {q}
정답 문단:
{c}

JSON 한 줄로만 답하라: {{"label": "답가능|모호|오류", "reason": "한 문장"}}"""


def main():
    from vllm import LLM, SamplingParams
    pairs = [json.loads(l) for l in open(ROOT / "data/train/pairs_m1.jsonl", encoding="utf-8")]
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9, seed=42, trust_remote_code=True)
    msgs = [[{"role": "user", "content": PROMPT.format(q=p["anchor"], c=p["positive"][:2500])}] for p in pairs]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)
    with open(ROOT / "outputs/midterm/pair_judge.jsonl", "w", encoding="utf-8") as f:
        for p, o in zip(pairs, outs):
            t = o.outputs[0].text
            m = re.search(r"\{.*\}", t, re.S)
            lab, reason = None, t[:200]
            if m:
                try:
                    j = json.loads(m.group(0))
                    lab, reason = j.get("label"), j.get("reason")
                except json.JSONDecodeError:
                    pass
            if lab not in ("답가능", "모호", "오류"):
                lab = next((l for l in ("오류", "모호", "답가능") if l in t), "답가능")
            f.write(json.dumps({"pair_id": p["pair_id"], "label": lab, "reason": reason}, ensure_ascii=False) + "\n")
    print("judged", len(pairs))


if __name__ == "__main__":
    main()
