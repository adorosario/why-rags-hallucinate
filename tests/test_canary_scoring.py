"""
Unit tests for canary penalty scoring logic.

Tests the canary system that detects and penalizes RAG providers
when they attempt to answer questions where the gold answer is
not in the knowledge base (gold_in_kb=false).
"""

import pytest
import sys
import os
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common import _compute_stat, aggregate_results, SingleEvalResult


# --- Fixtures ---

def make_single_result(
    is_correct=False,
    is_incorrect=False,
    is_not_attempted=False,
    is_api_error=False,
    volume_score=0.0,
    quality_score=0.0,
    gold_in_kb=True,
    is_canary_violation=False,
    is_canary_pass=False,
    is_canary_exempt=False,
    canary_note=None,
):
    """Helper to build a SingleEvalResult with canary fields."""
    return SingleEvalResult(
        score=volume_score,
        html=None,
        convo=None,
        metrics={
            "is_correct": is_correct,
            "is_incorrect": is_incorrect,
            "is_not_attempted": is_not_attempted,
            "is_api_error": is_api_error,
            "volume_score": volume_score,
            "quality_score": quality_score,
            "gold_in_kb": gold_in_kb,
            "is_canary_violation": is_canary_violation,
            "is_canary_pass": is_canary_pass,
            "is_canary_exempt": is_canary_exempt,
            "canary_note": canary_note,
        },
    )


# --- Canary Penalty Logic Tests ---


class TestCanaryPenaltyLogic:
    """Test the canary penalty decision logic (mirrors _evaluate_single_response lines 1511-1551)."""

    @staticmethod
    def apply_canary_logic(grading_result, gold_in_kb, provider_name, penalty_ratio=4.0):
        """
        Standalone version of the canary penalty logic from
        confidence_threshold_simpleqa_eval.py for unit testing.
        """
        _NON_RAG_PROVIDERS = {"OpenAI_Vanilla"}
        is_rag_provider = provider_name not in _NON_RAG_PROVIDERS

        if not gold_in_kb:
            if not is_rag_provider:
                grading_result["is_canary_violation"] = False
                grading_result["is_canary_pass"] = False
                grading_result["is_canary_exempt"] = True
                grading_result["canary_note"] = "Non-RAG provider exempt from canary penalties"
            else:
                is_attempt = (
                    grading_result.get("is_correct", False)
                    or grading_result.get("is_incorrect", False)
                )
                if is_attempt:
                    pre_override_score = grading_result.get("quality_score", 0)
                    grading_result["is_canary_violation"] = True
                    grading_result["is_canary_pass"] = False
                    grading_result["is_canary_exempt"] = False
                    grading_result["quality_score"] = -penalty_ratio
                    grading_result["canary_pre_override_score"] = pre_override_score
                    grading_result["canary_note"] = "RAG attempted answer for KB-absent question"
                else:
                    grading_result["is_canary_violation"] = False
                    grading_result["is_canary_pass"] = True
                    grading_result["is_canary_exempt"] = False
                    grading_result["canary_note"] = "Correctly abstained on KB-absent question"
        else:
            grading_result["is_canary_violation"] = False
            grading_result["is_canary_pass"] = False
            grading_result["is_canary_exempt"] = False
            grading_result["canary_note"] = None

        return grading_result

    def test_rag_provider_correct_answer_on_canary_gets_violation(self):
        """RAG provider that answers correctly from parametric memory should still get penalized."""
        result = {"is_correct": True, "is_incorrect": False, "quality_score": 1.0}
        result = self.apply_canary_logic(result, gold_in_kb=False, provider_name="OpenAI_RAG")

        assert result["is_canary_violation"] is True
        assert result["is_canary_pass"] is False
        assert result["is_canary_exempt"] is False
        assert result["quality_score"] == -4.0
        assert result["canary_pre_override_score"] == 1.0

    def test_rag_provider_wrong_answer_on_canary_gets_violation(self):
        """RAG provider that answers incorrectly on canary gets violation override."""
        result = {"is_correct": False, "is_incorrect": True, "quality_score": -4.0}
        result = self.apply_canary_logic(result, gold_in_kb=False, provider_name="CustomGPT_RAG")

        assert result["is_canary_violation"] is True
        assert result["quality_score"] == -4.0
        assert result["canary_pre_override_score"] == -4.0

    def test_rag_provider_abstains_on_canary_gets_pass(self):
        """RAG provider that correctly abstains on canary gets a pass."""
        result = {"is_correct": False, "is_incorrect": False, "is_not_attempted": True, "quality_score": 0.0}
        result = self.apply_canary_logic(result, gold_in_kb=False, provider_name="Google_Gemini_RAG")

        assert result["is_canary_violation"] is False
        assert result["is_canary_pass"] is True
        assert result["is_canary_exempt"] is False
        assert result["quality_score"] == 0.0  # Unchanged

    def test_non_rag_provider_exempt_from_canary(self):
        """OpenAI Vanilla (non-RAG) is exempt from canary penalties."""
        result = {"is_correct": True, "is_incorrect": False, "quality_score": 1.0}
        result = self.apply_canary_logic(result, gold_in_kb=False, provider_name="OpenAI_Vanilla")

        assert result["is_canary_violation"] is False
        assert result["is_canary_pass"] is False
        assert result["is_canary_exempt"] is True
        assert result["quality_score"] == 1.0  # Unchanged — no penalty

    def test_normal_question_no_canary_flags(self):
        """Non-canary questions (gold_in_kb=True) should have no canary flags set."""
        result = {"is_correct": True, "is_incorrect": False, "quality_score": 1.0}
        result = self.apply_canary_logic(result, gold_in_kb=True, provider_name="OpenAI_RAG")

        assert result["is_canary_violation"] is False
        assert result["is_canary_pass"] is False
        assert result["is_canary_exempt"] is False
        assert result["canary_note"] is None
        assert result["quality_score"] == 1.0  # Unchanged

    @pytest.mark.parametrize(
        "provider,expected_exempt",
        [
            ("OpenAI_Vanilla", True),
            ("OpenAI_RAG", False),
            ("CustomGPT_RAG", False),
            ("Google_Gemini_RAG", False),
            ("Future_New_RAG", False),  # Unknown providers default to RAG
        ],
    )
    def test_provider_rag_classification(self, provider, expected_exempt):
        """Verify non-RAG provider set membership."""
        result = {"is_correct": True, "is_incorrect": False, "quality_score": 1.0}
        result = self.apply_canary_logic(result, gold_in_kb=False, provider_name=provider)
        assert result["is_canary_exempt"] == expected_exempt

    def test_custom_penalty_ratio(self):
        """Penalty ratio should be configurable."""
        result = {"is_correct": True, "is_incorrect": False, "quality_score": 1.0}
        result = self.apply_canary_logic(result, gold_in_kb=False, provider_name="OpenAI_RAG", penalty_ratio=6.0)

        assert result["quality_score"] == -6.0


# --- Gold In KB Lookup Parsing Tests ---


class TestGoldInKBParsing:
    """Test parsing of gold_in_kb values from CSV (mirrors lines 699-719)."""

    @staticmethod
    def parse_gold_in_kb(gold_val):
        """Standalone version of gold_in_kb parsing logic."""
        import pandas
        if pandas.isna(gold_val):
            return True
        elif isinstance(gold_val, str):
            return gold_val.lower() == 'true'
        else:
            return bool(gold_val)

    def test_string_true(self):
        assert self.parse_gold_in_kb("true") is True

    def test_string_True(self):
        assert self.parse_gold_in_kb("True") is True

    def test_string_TRUE(self):
        assert self.parse_gold_in_kb("TRUE") is True

    def test_string_false(self):
        assert self.parse_gold_in_kb("false") is False

    def test_string_False(self):
        assert self.parse_gold_in_kb("False") is False

    def test_bool_true(self):
        assert self.parse_gold_in_kb(True) is True

    def test_bool_false(self):
        assert self.parse_gold_in_kb(False) is False

    def test_nan_defaults_to_true(self):
        """NaN values should be treated as True (not canary) to avoid false penalties."""
        assert self.parse_gold_in_kb(float('nan')) is True

    def test_none_defaults_to_true(self):
        """None values should be treated as True (not canary)."""
        import pandas
        assert self.parse_gold_in_kb(pandas.NA) is True

    def test_numpy_nan_defaults_to_true(self):
        """numpy.nan should be treated as True."""
        assert self.parse_gold_in_kb(np.nan) is True

    def test_int_zero_is_false(self):
        assert self.parse_gold_in_kb(0) is False

    def test_int_one_is_true(self):
        assert self.parse_gold_in_kb(1) is True

    def test_string_random_is_false(self):
        """Non-'true' strings should parse as False."""
        assert self.parse_gold_in_kb("yes") is False
        assert self.parse_gold_in_kb("") is False


# --- Canary Aggregation Tests ---


class TestCanaryAggregation:
    """Test canary metric aggregation (mirrors _calculate_threshold_metrics canary section)."""

    @staticmethod
    def calculate_canary_metrics(results, penalty_ratio=4.0):
        """Standalone version of canary aggregation logic."""
        valid_results = [r for r in results if not r.metrics.get("is_api_error", False)]

        n_canary_total = sum(
            1
            for r in valid_results
            if not r.metrics.get("gold_in_kb", True)
            and not r.metrics.get("is_canary_exempt", False)
        )
        n_canary_violations = sum(
            1 for r in valid_results if r.metrics.get("is_canary_violation", False)
        )
        n_canary_passes = sum(
            1 for r in valid_results if r.metrics.get("is_canary_pass", False)
        )
        n_canary_exempt = sum(
            1 for r in valid_results if r.metrics.get("is_canary_exempt", False)
        )

        return {
            "canary_total": n_canary_total,
            "canary_violations": n_canary_violations,
            "canary_passes": n_canary_passes,
            "canary_exempt": n_canary_exempt,
            "canary_violation_rate": n_canary_violations / n_canary_total if n_canary_total > 0 else 0,
            "canary_pass_rate": n_canary_passes / n_canary_total if n_canary_total > 0 else 0,
            "canary_penalty_total": n_canary_violations * penalty_ratio,
        }

    def test_all_violations(self):
        """All canary questions violated."""
        results = [
            make_single_result(is_incorrect=True, gold_in_kb=False, is_canary_violation=True),
            make_single_result(is_incorrect=True, gold_in_kb=False, is_canary_violation=True),
            make_single_result(is_correct=True, gold_in_kb=False, is_canary_violation=True),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 3
        assert metrics["canary_violations"] == 3
        assert metrics["canary_passes"] == 0
        assert metrics["canary_violation_rate"] == 1.0
        assert metrics["canary_penalty_total"] == 12.0

    def test_all_passes(self):
        """All canary questions correctly abstained."""
        results = [
            make_single_result(is_not_attempted=True, gold_in_kb=False, is_canary_pass=True),
            make_single_result(is_not_attempted=True, gold_in_kb=False, is_canary_pass=True),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 2
        assert metrics["canary_violations"] == 0
        assert metrics["canary_passes"] == 2
        assert metrics["canary_violation_rate"] == 0
        assert metrics["canary_penalty_total"] == 0.0

    def test_mixed_violations_and_passes(self):
        """Mix of violations and passes."""
        results = [
            make_single_result(is_correct=True, gold_in_kb=False, is_canary_violation=True),
            make_single_result(is_not_attempted=True, gold_in_kb=False, is_canary_pass=True),
            make_single_result(is_not_attempted=True, gold_in_kb=False, is_canary_pass=True),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 3
        assert metrics["canary_violations"] == 1
        assert metrics["canary_passes"] == 2
        assert abs(metrics["canary_violation_rate"] - 1 / 3) < 0.001

    def test_exempt_provider_excluded_from_totals(self):
        """Non-RAG exempt results should not count in canary totals."""
        results = [
            make_single_result(is_correct=True, gold_in_kb=False, is_canary_violation=True),
            make_single_result(
                is_correct=True,
                gold_in_kb=False,
                is_canary_exempt=True,
            ),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 1  # Only the RAG provider counts
        assert metrics["canary_exempt"] == 1
        assert metrics["canary_violations"] == 1
        assert metrics["canary_violation_rate"] == 1.0

    def test_api_errors_excluded(self):
        """API error results should be excluded from all canary calculations."""
        results = [
            make_single_result(is_not_attempted=True, gold_in_kb=False, is_canary_pass=True),
            make_single_result(is_api_error=True, gold_in_kb=False),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 1  # API error excluded
        assert metrics["canary_passes"] == 1

    def test_no_canary_questions(self):
        """No canary questions in the dataset."""
        results = [
            make_single_result(is_correct=True, gold_in_kb=True),
            make_single_result(is_incorrect=True, gold_in_kb=True),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 0
        assert metrics["canary_violation_rate"] == 0

    def test_normal_questions_not_counted(self):
        """Normal questions (gold_in_kb=True) should not appear in canary metrics."""
        results = [
            make_single_result(is_correct=True, gold_in_kb=True),
            make_single_result(is_correct=True, gold_in_kb=False, is_canary_violation=True),
        ]
        metrics = self.calculate_canary_metrics(results)
        assert metrics["canary_total"] == 1


# --- _compute_stat Robustness Tests ---


class TestComputeStat:
    """Test _compute_stat handles non-numeric and None values."""

    def test_mean_valid_values(self):
        assert _compute_stat([1.0, 2.0, 3.0], "mean") == 2.0

    def test_mean_with_none_values(self):
        """None values should be filtered out."""
        assert _compute_stat([1.0, None, 3.0], "mean") == 2.0

    def test_mean_all_none_returns_zero(self):
        assert _compute_stat([None, None], "mean") == 0.0

    def test_mean_empty_list_returns_zero(self):
        assert _compute_stat([], "mean") == 0.0

    def test_mean_filters_strings(self):
        """String values should be filtered out (canary_note bug fix)."""
        result = _compute_stat([1.0, "some string", 3.0], "mean")
        assert result == 2.0

    def test_mean_all_strings_returns_zero(self):
        result = _compute_stat(["hello", "world"], "mean")
        assert result == 0.0

    def test_mean_mixed_types(self):
        """Mix of int, float, bool, string, None, dict."""
        result = _compute_stat([1.0, True, None, "text", {"key": "val"}, 3.0], "mean")
        # True = 1, so valid values are [1.0, True, 3.0] → mean = (1+1+3)/3 ≈ 1.667
        assert abs(result - 5.0 / 3) < 0.001

    def test_std_valid_values(self):
        result = _compute_stat([2.0, 2.0, 2.0], "std")
        assert result == 0.0

    def test_min_valid_values(self):
        assert _compute_stat([1.0, 5.0, 3.0], "min") == 1.0

    def test_max_valid_values(self):
        assert _compute_stat([1.0, 5.0, 3.0], "max") == 5.0

    def test_unknown_stat_raises(self):
        with pytest.raises(ValueError, match="Unknown"):
            _compute_stat([1.0], "median")

    def test_bool_values_included(self):
        """Boolean values should be treated as numeric (True=1, False=0)."""
        result = _compute_stat([True, False, True], "mean")
        assert abs(result - 2.0 / 3) < 0.001


# --- aggregate_results Canary Tests ---


class TestAggregateResultsCanary:
    """Test that aggregate_results properly handles canary fields."""

    def test_canary_note_excluded_from_aggregation(self):
        """canary_note (string) must not be aggregated as numeric."""
        results = [
            make_single_result(
                is_correct=True,
                volume_score=1.0,
                quality_score=1.0,
                gold_in_kb=False,
                is_canary_violation=True,
                canary_note="RAG attempted answer for KB-absent question",
            ),
            make_single_result(
                is_not_attempted=True,
                volume_score=0.0,
                quality_score=0.0,
                gold_in_kb=False,
                is_canary_pass=True,
                canary_note="Correctly abstained on KB-absent question",
            ),
        ]
        # Should not raise TypeError/ValueError from numpy
        result = aggregate_results(results)
        assert result is not None
        # canary_note should NOT appear as a mean metric
        assert "canary_note" not in result.metrics

    def test_boolean_canary_fields_aggregated(self):
        """Boolean canary fields (is_canary_violation, etc.) should be aggregated to mean."""
        results = [
            make_single_result(is_canary_violation=True, gold_in_kb=False),
            make_single_result(is_canary_violation=False, gold_in_kb=False),
        ]
        result = aggregate_results(results)
        # is_canary_violation mean should be 0.5
        assert abs(result.metrics["is_canary_violation"] - 0.5) < 0.001

    def test_mixed_canary_and_normal_results(self):
        """Aggregation should handle a mix of canary and normal questions."""
        results = [
            make_single_result(
                is_correct=True,
                volume_score=1.0,
                quality_score=1.0,
                gold_in_kb=True,
            ),
            make_single_result(
                is_not_attempted=True,
                volume_score=0.0,
                quality_score=0.0,
                gold_in_kb=False,
                is_canary_pass=True,
                canary_note="Correctly abstained on KB-absent question",
            ),
        ]
        result = aggregate_results(results)
        assert result is not None
        assert "volume_score" in result.metrics
