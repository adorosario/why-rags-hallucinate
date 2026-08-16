"""
Cross-family judge panel: N judges grade independently, majority vote decides.

Rationale (paper methodology): a single-family judge has a conflict of
interest — GPT judging OpenAI RAG, or Claude judging a Claude-backed
CustomGPT. A GPT + Claude + Gemini panel balances the biases and lets us
report inter-judge agreement as evidence of grading reliability.

Vote rules:
- Each judge returns JSON {reasoning, grade A/B, confidence, consistency_check}.
- Majority of valid A/B votes wins.
- Tie (possible only when a judge errors or returns unparseable output):
  the primary judge's (first in list) valid vote wins; if none, grade C
  (NOT_ATTEMPTED) so a broken panel can never award or penalize points.
- Every vote, error, latency, and the agreement level is returned for audit
  logging; nothing is discarded.
"""

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, Dict, List, Tuple

from src.custom_types import MessageList, SamplerBase


def build_default_panel(use_flex_tier: bool = False) -> "JudgePanel":
    """
    Build the standard cross-family panel: GPT-5.4 (primary/tie-breaker),
    Claude Sonnet 5, Gemini 3.1 Pro — all non-reasoning, deterministic settings.
    """
    from sampler.chat_completion_sampler import ChatCompletionSampler
    from sampler.judge_samplers import ClaudeJudgeSampler, GeminiJudgeSampler

    gpt_kwargs = dict(
        model="gpt-5.4",
        temperature=0,
        seed=42,
        reasoning_effort="low",
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "judge_evaluation",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "reasoning": {"type": "string"},
                        "grade": {"type": "string", "enum": ["A", "B"]},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "consistency_check": {"type": "string"},
                    },
                    "required": ["reasoning", "grade", "confidence", "consistency_check"],
                    "additionalProperties": False,
                },
            },
        },
    )
    if use_flex_tier:
        gpt_kwargs["service_tier"] = "flex"
    gpt_judge = ChatCompletionSampler(**gpt_kwargs)

    return JudgePanel([
        ("gpt", gpt_judge),
        ("claude", ClaudeJudgeSampler()),
        ("gemini", GeminiJudgeSampler()),
    ])


def parse_judge_json(text: str) -> Dict[str, Any]:
    """Parse a judge's JSON verdict, tolerating markdown fences and stray prose."""
    if not text:
        raise ValueError("empty judge response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Strip markdown fences if present, then decode the FIRST valid JSON
        # object and ignore trailing junk (Gemini sometimes emits a stray
        # closing brace or prose after the object)
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        candidate = fenced.group(1) if fenced else text
        start = candidate.find("{")
        if start == -1:
            raise ValueError(f"no JSON object found in judge response: {text[:200]}")
        obj, _ = json.JSONDecoder().raw_decode(candidate[start:])
        if not isinstance(obj, dict):
            raise ValueError(f"judge response JSON is not an object: {text[:200]}")
        return obj


class JudgePanel:
    """Panel of independent LLM judges with majority voting."""

    def __init__(self, judges: List[Tuple[str, SamplerBase]], judge_timeout_s: float = 300.0):
        """
        Args:
            judges: list of (judge_name, sampler). The FIRST judge is the
                    tie-breaker when a tie arises from judge failures.
            judge_timeout_s: hard wall-clock cap per judge call. A judge that
                    exceeds it gets an ERROR vote instead of stalling the
                    grading (a hung judge otherwise blocks the whole panel).
        """
        if len(judges) < 2:
            raise ValueError("JudgePanel requires at least 2 judges")
        self.judges = judges
        self.judge_timeout_s = judge_timeout_s

    def describe(self) -> List[Dict[str, str]]:
        """Judge roster for audit logging."""
        return [
            {"judge": name, "model": getattr(s, "model", type(s).__name__)}
            for name, s in self.judges
        ]

    def _call_judge(self, name: str, sampler: SamplerBase, prompt_messages: MessageList) -> Dict[str, Any]:
        vote: Dict[str, Any] = {"judge": name, "model": getattr(sampler, "model", type(sampler).__name__)}
        start = time.time()
        try:
            raw = sampler(prompt_messages)
            vote["latency_ms"] = (time.time() - start) * 1000
            data = parse_judge_json(raw)
            grade = str(data.get("grade", "")).strip().upper()
            vote["grade"] = grade if grade in ("A", "B") else "INVALID"
            vote["confidence"] = float(data.get("confidence", 0.0) or 0.0)
            vote["reasoning"] = data.get("reasoning", "")
            vote["consistency_check"] = data.get("consistency_check", "")
            vote["raw_response"] = raw
        except Exception as e:
            vote["latency_ms"] = (time.time() - start) * 1000
            vote["grade"] = "ERROR"
            vote["confidence"] = 0.0
            vote["reasoning"] = ""
            vote["error"] = str(e)
        return vote

    def grade(self, prompt_messages: MessageList) -> Dict[str, Any]:
        """
        Run all judges in parallel and majority-vote.

        Returns a dict shaped like a single judge's verdict (grade, reasoning,
        confidence, consistency_check) plus a "panel" key with full vote data.
        """
        pool = ThreadPoolExecutor(max_workers=len(self.judges))
        futures = [
            (name, sampler, pool.submit(self._call_judge, name, sampler, prompt_messages))
            for name, sampler in self.judges
        ]
        votes = []
        for name, sampler, fut in futures:
            try:
                votes.append(fut.result(timeout=self.judge_timeout_s))
            except FuturesTimeoutError:
                votes.append({
                    "judge": name,
                    "model": getattr(sampler, "model", type(sampler).__name__),
                    "grade": "ERROR",
                    "confidence": 0.0,
                    "reasoning": "",
                    "latency_ms": self.judge_timeout_s * 1000,
                    "error": f"judge timed out after {self.judge_timeout_s}s",
                })
        # Don't wait for hung threads; let them die with the process
        pool.shutdown(wait=False)

        result = tally_votes(votes, n_judges=len(self.judges))
        result["panel"]["judges"] = self.describe()
        return result


def tally_votes(votes: List[Dict[str, Any]], n_judges: int) -> Dict[str, Any]:
    """
    Turn a list of judge votes into a final panel verdict.

    Pure function shared by JudgePanel.grade() and the post-hoc backfill
    (scripts/analysis/rejudge_missing_votes.py) so both apply IDENTICAL rules:
    majority of valid A/B votes wins; on a tie the first valid vote in list
    order (the primary judge) decides; no valid votes -> grade C.
    """
    valid = [v for v in votes if v["grade"] in ("A", "B")]
    counts = Counter(v["grade"] for v in valid)
    tie_break_used = False

    if counts and counts.most_common(1)[0][1] > len(valid) / 2:
        final_grade = counts.most_common(1)[0][0]
    elif valid:
        # Tie (only possible with a failed/invalid judge): primary judge decides
        tie_break_used = True
        primary_vote = next((v for v in votes if v["grade"] in ("A", "B")), None)
        final_grade = primary_vote["grade"]
    else:
        # No valid votes at all: refuse to grade rather than guess
        tie_break_used = True
        final_grade = "C"

    majority_votes = [v for v in valid if v["grade"] == final_grade]
    unanimous = len(valid) == n_judges and len(counts) == 1

    # Synthesize a combined reasoning string for logs/reports
    reasoning = " | ".join(
        f"[{v['judge']}:{v['grade']}] {v.get('reasoning', '')[:500]}" for v in votes
    )
    confidence = (
        sum(v["confidence"] for v in majority_votes) / len(majority_votes)
        if majority_votes else 0.0
    )

    return {
        "grade": final_grade,
        "reasoning": reasoning,
        "confidence": confidence,
        "consistency_check": f"panel majority {counts.get(final_grade, 0)}/{n_judges}",
        "panel": {
            "votes": votes,
            "vote_counts": dict(counts),
            "valid_votes": len(valid),
            "unanimous": unanimous,
            "majority_size": counts.get(final_grade, 0),
            "tie_break_used": tie_break_used,
        },
    }
