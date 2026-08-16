"""Tests for the quota-backfill script (rejudge_missing_votes.py) — no API calls."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "rejudge_missing_votes", REPO / "scripts/analysis/rejudge_missing_votes.py"
)
rejudge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rejudge)


class FakeGeminiJudge:
    """Always votes B with valid JSON."""
    model = "fake-gemini"

    def _pack_message(self, role, content):
        return {"role": role, "content": content}

    def __call__(self, messages):
        return json.dumps({"reasoning": "backfill", "grade": "B",
                           "confidence": 0.9, "consistency_check": "ok"})


class FakePanel:
    judges = [("gpt", None), ("claude", None), ("gemini", FakeGeminiJudge())]


def make_record(qid, votes, final, tie_break=False):
    counts = {}
    for v in votes:
        if v["grade"] in ("A", "B"):
            counts[v["grade"]] = counts.get(v["grade"], 0) + 1
    return {
        "question_id": qid,
        "grades": {"Provider_01": final},
        "judge": {"prompt": f"grade {qid}", "reasoning": "orig", "response": "{}"},
        "metadata": {
            "real_provider_name": "OpenAI_RAG",
            "panel": {
                "votes": votes,
                "vote_counts": counts,
                "valid_votes": sum(counts.values()),
                "unanimous": False,
                "majority_size": max(counts.values(), default=0),
                "tie_break_used": tie_break,
            },
        },
    }


def vote(judge, grade, **kw):
    return {"judge": judge, "model": f"m-{judge}", "grade": grade,
            "confidence": 0.9, "reasoning": "r", **kw}


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    records = [
        # healthy: no ERROR votes -> passthrough
        make_record("simpleqa_0001",
                    [vote("gpt", "A"), vote("claude", "A"), vote("gemini", "A")], "CORRECT"),
        # gemini ERROR, others agree 2-0 A -> backfilled B cannot flip
        make_record("simpleqa_0002",
                    [vote("gpt", "A"), vote("claude", "A"),
                     vote("gemini", "ERROR", error="429 quota")], "CORRECT"),
        # gemini ERROR, gpt/claude split, tie-break said A -> backfilled B flips to B
        make_record("simpleqa_0003",
                    [vote("gpt", "A"), vote("claude", "B"),
                     vote("gemini", "ERROR", error="429 quota")], "CORRECT", tie_break=True),
    ]
    (tmp_path / "judge_evaluations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n")
    monkeypatch.setattr(rejudge, "build_default_panel", lambda: FakePanel())
    return tmp_path


def run_main(run_dir, *extra):
    sys_argv = ["rejudge", "--run-dir", str(run_dir), "--judge", "gemini", *extra]
    orig = sys.argv
    sys.argv = sys_argv
    try:
        rejudge.main()
    finally:
        sys.argv = orig


def test_backfill_end_to_end(run_dir, capsys):
    run_main(run_dir)
    out = {json.loads(l)["question_id"]: json.loads(l)
           for l in open(run_dir / "judge_evaluations_backfilled.jsonl")}

    # healthy record untouched
    assert out["simpleqa_0001"]["metadata"]["panel"].get("backfilled") is None

    # 2-0 majority survives the backfilled dissent; now 2/3 with 3 valid votes
    r2 = out["simpleqa_0002"]
    assert r2["grades"]["Provider_01"] == "CORRECT"
    assert r2["metadata"]["panel"]["backfilled"] is True
    assert r2["metadata"]["panel"]["valid_votes"] == 3
    gem = next(v for v in r2["metadata"]["panel"]["votes"] if v["judge"] == "gemini")
    assert gem["grade"] == "B" and "backfilled_at" in gem

    # tie-broken record flips once the real third vote lands
    r3 = out["simpleqa_0003"]
    assert r3["grades"]["Provider_01"] == "INCORRECT"
    assert r3["metadata"]["panel"]["tie_break_used"] is False

    # flip is reported loudly
    assert "FINAL GRADE FLIPS (1)" in capsys.readouterr().out

    # rejudge log records both recasts
    log = [json.loads(l) for l in open(run_dir / "rejudge_log.jsonl")]
    assert len(log) == 2 and all(e["status"] == "recast" for e in log)
    assert sum(e["flipped"] for e in log) == 1


def test_dry_run_writes_nothing(run_dir, capsys):
    run_main(run_dir, "--dry-run")
    assert not (run_dir / "judge_evaluations_backfilled.jsonl").exists()
    assert not (run_dir / "rejudge_log.jsonl").exists()
    assert "ERROR votes by 'gemini': 2" in capsys.readouterr().out


def test_original_file_never_modified(run_dir):
    before = (run_dir / "judge_evaluations.jsonl").read_text()
    run_main(run_dir)
    assert (run_dir / "judge_evaluations.jsonl").read_text() == before
