"""Unit tests for the cross-family judge panel (mocked judges, no API calls)."""

import json

import pytest

from src.judge_panel import JudgePanel, parse_judge_json


class FakeJudge:
    """Sampler stub returning a fixed response (or raising)."""

    def __init__(self, grade=None, confidence=0.9, raw=None, error=None, model="fake-model"):
        self.model = model
        self._raw = raw
        self._grade = grade
        self._confidence = confidence
        self._error = error

    def _pack_message(self, role, content):
        return {"role": role, "content": content}

    def __call__(self, message_list):
        if self._error:
            raise RuntimeError(self._error)
        if self._raw is not None:
            return self._raw
        return json.dumps({
            "reasoning": f"reasoning for {self._grade}",
            "grade": self._grade,
            "confidence": self._confidence,
            "consistency_check": "ok",
        })


PROMPT = [{"role": "user", "content": "grade this"}]


class TestParseJudgeJson:
    def test_plain_json(self):
        assert parse_judge_json('{"grade": "A"}')["grade"] == "A"

    def test_markdown_fenced(self):
        assert parse_judge_json('```json\n{"grade": "B"}\n```')["grade"] == "B"

    def test_json_with_prose(self):
        assert parse_judge_json('Sure! {"grade": "A"} hope that helps')["grade"] == "A"

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            parse_judge_json("")

    def test_no_json_raises(self):
        with pytest.raises(ValueError):
            parse_judge_json("no json here")

    def test_trailing_junk_after_object(self):
        # Observed live from Gemini: valid object followed by a stray brace
        assert parse_judge_json('{"grade": "A"}\n}')["grade"] == "A"

    def test_trailing_prose_after_object(self):
        assert parse_judge_json('{"grade": "B"} that is my verdict')["grade"] == "B"


class TestJudgePanelVoting:
    def test_unanimous_a(self):
        panel = JudgePanel([("g", FakeJudge("A")), ("c", FakeJudge("A")), ("m", FakeJudge("A"))])
        result = panel.grade(PROMPT)
        assert result["grade"] == "A"
        assert result["panel"]["unanimous"] is True
        assert result["panel"]["majority_size"] == 3
        assert result["panel"]["tie_break_used"] is False

    def test_majority_two_to_one(self):
        panel = JudgePanel([("g", FakeJudge("A")), ("c", FakeJudge("B")), ("m", FakeJudge("A"))])
        result = panel.grade(PROMPT)
        assert result["grade"] == "A"
        assert result["panel"]["unanimous"] is False
        assert result["panel"]["majority_size"] == 2
        assert result["panel"]["vote_counts"] == {"A": 2, "B": 1}

    def test_majority_b_wins(self):
        panel = JudgePanel([("g", FakeJudge("B")), ("c", FakeJudge("B")), ("m", FakeJudge("A"))])
        assert panel.grade(PROMPT)["grade"] == "B"

    def test_one_judge_fails_majority_still_works(self):
        panel = JudgePanel([("g", FakeJudge("A")), ("c", FakeJudge(error="boom")), ("m", FakeJudge("A"))])
        result = panel.grade(PROMPT)
        assert result["grade"] == "A"
        assert result["panel"]["valid_votes"] == 2
        assert result["panel"]["tie_break_used"] is False
        errored = [v for v in result["panel"]["votes"] if v["grade"] == "ERROR"]
        assert len(errored) == 1 and "boom" in errored[0]["error"]

    def test_tie_after_failure_primary_judge_decides(self):
        # gpt says A, claude fails, gemini says B -> 1-1 tie -> primary (gpt) wins
        panel = JudgePanel([("g", FakeJudge("A")), ("c", FakeJudge(error="down")), ("m", FakeJudge("B"))])
        result = panel.grade(PROMPT)
        assert result["grade"] == "A"
        assert result["panel"]["tie_break_used"] is True

    def test_all_judges_fail_grades_c(self):
        panel = JudgePanel([("g", FakeJudge(error="x")), ("c", FakeJudge(error="y")), ("m", FakeJudge(error="z"))])
        result = panel.grade(PROMPT)
        assert result["grade"] == "C"
        assert result["panel"]["valid_votes"] == 0

    def test_invalid_grade_treated_as_invalid_vote(self):
        panel = JudgePanel([
            ("g", FakeJudge(raw='{"grade": "Z", "confidence": 1}')),
            ("c", FakeJudge("B")),
            ("m", FakeJudge("B")),
        ])
        result = panel.grade(PROMPT)
        assert result["grade"] == "B"
        assert result["panel"]["valid_votes"] == 2

    def test_confidence_is_mean_of_majority(self):
        panel = JudgePanel([
            ("g", FakeJudge("A", confidence=0.8)),
            ("c", FakeJudge("A", confidence=0.6)),
            ("m", FakeJudge("B", confidence=1.0)),
        ])
        result = panel.grade(PROMPT)
        assert result["grade"] == "A"
        assert abs(result["confidence"] - 0.7) < 1e-9

    def test_requires_two_judges(self):
        with pytest.raises(ValueError):
            JudgePanel([("solo", FakeJudge("A"))])

    def test_reasoning_names_all_judges(self):
        panel = JudgePanel([("g", FakeJudge("A")), ("c", FakeJudge("A")), ("m", FakeJudge("B"))])
        reasoning = panel.grade(PROMPT)["reasoning"]
        for name in ("g", "c", "m"):
            assert f"[{name}:" in reasoning

    def test_raw_response_preserved_in_votes(self):
        panel = JudgePanel([("g", FakeJudge("A")), ("c", FakeJudge("A"))])
        votes = panel.grade(PROMPT)["panel"]["votes"]
        assert all("raw_response" in v for v in votes)

    def test_hung_judge_times_out_and_majority_decides(self):
        import time as _time

        class HangingJudge(FakeJudge):
            def __call__(self, message_list):
                _time.sleep(10)
                return super().__call__(message_list)

        panel = JudgePanel(
            [("g", FakeJudge("B")), ("c", HangingJudge("A")), ("m", FakeJudge("B"))],
            judge_timeout_s=0.5,
        )
        result = panel.grade(PROMPT)
        assert result["grade"] == "B"
        timed_out = [v for v in result["panel"]["votes"] if v["grade"] == "ERROR"]
        assert len(timed_out) == 1 and "timed out" in timed_out[0]["error"]
