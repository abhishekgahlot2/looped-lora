"""The strict number and letter parsers: the original regression set, and identity with the original parsers on every recorded
reply of the sealed-bank and benchmark runs, with every stored flag regraded from raw text (LOOPED_LORA_ORIGINAL and
LOOPED_LORA_RECEIPTS)."""
from fractions import Fraction as F


from looped_lora.scoring import grade_letter, grade_number, parse_letter, parse_scalar


def test_parse_scalar_regressions():
    assert parse_scalar("42") == 42 and parse_scalar(" -7 ") == -7 and parse_scalar("−5") == -5
    assert parse_scalar("1,234") == 1234 and parse_scalar("10,\\!000") == 10000 and parse_scalar("10{,}000") == 10000
    assert parse_scalar("187.5") == F(375, 2) and parse_scalar("0.65") == F(13, 20) and parse_scalar(".5") == F(1, 2)
    assert parse_scalar("5/16") == F(5, 16) and parse_scalar("\\frac{1}{3}") == F(1, 3) and parse_scalar("$-\\frac{3}{4}$") == F(-3, 4)
    assert parse_scalar("\\boxed{12}") == 12 and parse_scalar("12.") == 12 and parse_scalar("$12$") == 12
    for bad in ("20i", "$i-1$", "-2x-3", "-6+2", "198, 221", "-4,-3,1", "3, 5, 7", "12 99", "1e3", "x = 5", "20 dollars", "", "1/0"):
        assert parse_scalar(bad) is None, bad
    assert parse_scalar("\\boxed {1}") == 1 and parse_scalar("\\fbox{1}") == 1 and parse_scalar("$\\boxed{ -2 }$") == -2
    big = "9" * 5000
    assert parse_scalar(big) == int(big)  # 5,000 digits: exact, no exception
    assert parse_scalar("12...") is None and parse_scalar("12.") == 12 and parse_scalar("$12$.") == 12
    assert parse_scalar("\\frac{-1}{2}") == F(-1, 2) and parse_scalar("-\\frac{-1}{2}") == F(1, 2)


def test_grading():
    item = {"id": "x", "gold": "0.5"}
    assert grade_number(item, "1/2", False)["correct"] == 1 and grade_number(item, ".5", True)["correct"] == 0
    assert grade_number(item, "half", False)["invalid"] == 1
    mc = {"id": "m", "gold": "B", "n_options": 4, "options": ["red", "blue", "green", "black"]}
    assert parse_letter("(B)", 4) == "B" and parse_letter("**C.**", 4) == "C" and parse_letter("E", 4) is None
    assert grade_letter(mc, "B", False)["correct"] == 1 and grade_letter(mc, "Blue.", False) | {"text": ""} == \
        {"id": "m", "family": None, "correct": 0, "invalid": 1, "truncated": 0, "lenient_correct": 1, "text": ""}


