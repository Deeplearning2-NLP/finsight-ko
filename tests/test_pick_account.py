"""Account choice in scripts/numeric_qa_v2.py must not depend on set / hash order (12/15 fix)."""
import os
import subprocess
import sys
from itertools import permutations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from numeric_qa_v2 import pick_account  # noqa: E402


@pytest.mark.parametrize("q, names, want", [
    # same length, both whole terms -> dictionary order
    ("2022년 연결 당기순이익은 얼마야? 비지배지분까지 포함해서.", ["비지배지분", "당기순이익", "자본총계"], "당기순이익"),
    # both whole terms -> longer name
    ("연결 현금및현금성자산은 얼마야? 단기금융상품은 빼고.", ["단기금융상품", "현금및현금성자산", "현금"], "현금및현금성자산"),
    # whole term wins over a longer name that is only part of a word (연구개발비 in 연구개발비용)
    ("연구개발비용 말고 재고자산은 얼마인가?", ["연구개발비", "재고자산"], "재고자산"),
    # no whole term -> longest partial match, as before
    ("연구개발비용 총액은 얼마인가?", ["연구개발비", "개발비"], "연구개발비"),
    # name written with spaces in the question
    ("상각후원가 측정 대출채권 장부금액은 얼마인가?", ["대출채권", "상각후원가측정대출채권"], "상각후원가측정대출채권"),
    ("배당 정책을 알려줘", ["재고자산"], None),
])
def test_rule_and_input_order(q, names, want):
    for p in permutations(names):
        assert pick_account(q, p) == want


def test_spelling_variants_are_ordered():
    names = ["상각후원가측정대출채권", "상각후원가측정 대출채권"]
    q = "상각후원가 측정 대출채권은 얼마인가?"
    assert pick_account(q, names) == pick_account(q, names[::-1])


def test_independent_of_hash_seed():
    code = ("import sys; sys.path.insert(0, 'scripts'); from numeric_qa_v2 import pick_account; "
            "print(pick_account('2022년 연결 당기순이익은 얼마야? 비지배지분까지 포함해서.', {'비지배지분', '당기순이익', '자본총계'}))")
    got = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=os.environ | {"PYTHONHASHSEED": str(s)},
                          capture_output=True, text=True, check=True).stdout.strip() for s in range(6)}
    assert got == {"당기순이익"}
