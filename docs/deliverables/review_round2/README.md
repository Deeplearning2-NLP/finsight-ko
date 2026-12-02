# 학습 쌍 2차 검수 (101쌍, 12/3~)

교수님 요청 "약 200쌍"을 채우는 2차 검수다. 1차 99쌍과 겹치지 않게 101쌍을 seed 43으로 뽑았다(`scripts/make_review_sheets_round2.py`).

| 담당 | 파일 | 행 수 |
|---|---|---|
| 임병건 | `review_pairs_임병건.csv` | 39 |
| 백윤우 | `review_pairs_백윤우.csv` | 39 |
| 박채영 | `review_pairs_박채영.csv` | 38 |

- **이번에는 서로 상의하지 않고 각자 판정한다.** 각 시트의 5행은 다른 사람 시트와 겹치고(모두 15쌍), 이 겹친 쌍으로 독립 일치도 κ를 잰다. 어느 행이 겹치는지는 표시하지 않았다.
- 판정 4종(답가능 / 베끼기 / 모호 / 오류)과 기준은 1차와 같다(`docs/deliverables/review_README.md` 1절). 이유 칸에는 한 줄을 쓴다.
- 채운 CSV를 같은 이름으로 이 폴더에 덮어쓴 뒤 집계한다.
  - 2차만: `python scripts/tally_human_review.py --dir docs/deliverables/review_round2 --no-eval --out docs/deliverables/review_round2/review_tally.md` (κ 켬)
  - 1차 + 2차 200쌍: `python scripts/tally_pairs_200.py` → `review_tally_200.md`
