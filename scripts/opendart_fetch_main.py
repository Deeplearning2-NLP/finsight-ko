"""I2: fetch (and cache) OpenDART 정기보고서 주요정보 for the 10 evaluation companies x FY2022-2024 사업보고서.
Endpoints: empSttus (직원 현황), alotMatter (배당), hmvAuditAllSttus (이사·감사 전체 보수), hyslrSttus (최대주주).
Every response is cached by finsight.opendart under data/raw/opendart/<endpoint>/; the number of network calls made
in this run is printed (daily limit 20,000; cached responses make no call). status 013 = no data (kept as such).
Usage: python scripts/opendart_fetch_main.py -> outputs/midterm/opendart_main_fetch.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finsight import opendart as od  # noqa: E402

COMP = ["삼성전자", "SK하이닉스", "LG전자", "현대자동차", "기아", "SK텔레콤", "한국전력공사", "국민은행", "HMM", "두나무"]
EP = ["empSttus", "alotMatter", "hmvAuditAllSttus", "hyslrSttus"]
codes = od.corp_codes()
calls, status = 0, {}
for c in COMP:
    cc = codes[c]["corp_code"]
    for y in (2022, 2023, 2024):
        for ep in EP:
            p = {"corp_code": cc, "bsns_year": str(y), "reprt_code": "11011"}
            cached = od._cache_path(ep, p, "json").exists()
            d = json.loads(od._get(ep, p, "json"))
            calls += not cached
            status[f"{c}|{y}|{ep}"] = {"status": d.get("status"), "rows": len(d.get("list", []))}
out = {"network_calls_this_run": calls, "daily_limit": 20000, "status": status}
(ROOT / "outputs/midterm/opendart_main_fetch.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("calls", calls, {k: sum(1 for v in status.values() if v["status"] == k) for k in {v["status"] for v in status.values()}})
