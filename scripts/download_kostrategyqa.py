"""I4: download Ko-StrategyQA (MTEB Korean retrieval; queries/corpus/qrels) into data/raw/kostrategyqa (git-ignored)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/kostrategyqa"
OUT.mkdir(parents=True, exist_ok=True)
from datasets import load_dataset  # noqa: E402

for cfg in ("corpus", "queries", "default"):
    try:
        ds = load_dataset("taeminlee/Ko-StrategyQA", cfg)
    except Exception as e:  # noqa: BLE001
        print("fail", cfg, str(e)[:200])
        continue
    for split, d in ds.items():
        d.to_json(str(OUT / f"{cfg}_{split}.jsonl"), force_ascii=False)
        print(cfg, split, len(d))
print(sorted(p.name for p in OUT.iterdir()))
