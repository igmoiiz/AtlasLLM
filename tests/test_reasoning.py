"""Milestone 12 data: addition problems, worked traces, and the answer checker."""

import json

import pytest

from data_pipeline import reasoning as r


def test_spaced_writes_one_digit_per_token_boundary():
    assert r.spaced(48213) == "4 8 2 1 3"
    assert r.spaced(0) == "0"


def test_trace_carries_and_lists_digits_right_to_left():
    lines = r.trace(9659, 19676).splitlines()
    assert lines[0] == "9 + 6 + 0 = 15, write 5 carry 1"
    assert lines[-2] == "0 + 1 + 1 = 2, write 2 carry 0"
    assert lines[-1] == "digits: 5 3 3 9 2"  # 29335 reversed


def test_trace_writes_final_carry():
    assert r.trace(99, 1).splitlines()[-2:] == ["write 1", "digits: 0 0 1"]


@pytest.mark.parametrize("think", [True, False])
def test_rendered_response_is_judged_correct(think):
    for a, b in [(12, 34), (999, 1), (45823, 9571), (100000, 999999)]:
        assert r.is_correct(r.response(a, b, think), a, b)
        assert not r.is_correct(r.response(a, b, think), a, b + 1)


def test_parse_ignores_numbers_inside_the_trace():
    assert r.parse_answer("<think>\nAnswer: 1 2\n</think>\nAnswer: 3 4") == 34


def test_unclosed_trace_is_a_failure():
    assert r.parse_answer("<think>\n1 + 2 + 0 = 3, write 3 carry 0\nAnswer: 3") is None


def test_parse_needs_a_whole_answer_line():
    assert r.parse_answer("Answer: 1 2 and more") is None
    assert r.parse_answer("no answer here") is None
    assert r.parse_answer("Answer: 7\n") == 7


def test_problems_are_distinct_deterministic_and_in_range():
    a = r.problems(seed=1, count=500, min_digits=2, max_digits=4)
    assert a == r.problems(seed=1, count=500, min_digits=2, max_digits=4)
    assert len(set(a)) == 500
    assert all(10 <= x <= 9999 and 10 <= y <= 9999 for x, y in a)


def test_held_out_problems_never_overlap_training():
    config = {"reasoning": {"seed": 1, "count": 2000, "min_digits": 2, "max_digits": 2,
                            "test_seed": 2, "test_count": 300}}
    train = set(r.problems(1, 2000, 2, 2))
    held = r.held_out_problems(config)
    assert len(held) == 300 and not train & set(held)


def test_rendered_rows_survive_normalization(tmp_path):
    from data_pipeline import documents

    path = r.write_records([(45, 67)], think=True, path=tmp_path / "records.jsonl")
    row = json.loads(path.read_text(encoding="utf-8"))
    assert documents.normalize_text(row["response"]) == row["response"]


class _FakeEngine:
    """Answers every problem with the rendered think response; wrong when a + b is odd."""

    class _Tok:
        def decode(self, ids):
            return ids[0]

    tokenizer = _Tok()

    def generate(self, prompt, **_):
        from types import SimpleNamespace

        digits = prompt.split("What is ")[1].split("?")[0].split(" + ")
        a, b = (int(d.replace(" ", "")) for d in digits)
        total = a + b if (a + b) % 2 == 0 else a + b + 1
        text = r.response(a, b, think=True).replace(f"Answer: {r.spaced(a + b)}", f"Answer: {r.spaced(total)}")
        return SimpleNamespace(token_ids=["<prompt>", text], prompt_tokens=1, finished_reason="eos")


def test_evaluate_scores_exact_match_by_digits():
    from evaluation.reasoning import evaluate

    pairs = [(10, 20), (10, 21), (100, 200), (100, 201)]
    result = evaluate(_FakeEngine(), pairs)
    assert result["n"] == 4 and result["accuracy"] == 0.5 and result["truncated"] == 0
    assert result["by_digits"] == {2: {"n": 2, "accuracy": 0.5}, 3: {"n": 2, "accuracy": 0.5}}
