"""
Build the hard-question set for the mini-run gauntlet.

Mines every archived run in results/run_* for questions where ANY provider:
  1. answered incorrectly (judge grade INCORRECT),
  2. abstained on a question whose answer IS in the KB (bad abstention), or
  3. attempted an answer on a canary question (gold_in_kb=false — violation),
then unions those with all canaries from canary_question_ids.txt.

Output: hard_set_question_ids.txt (one question_id per line, sorted) plus a
breakdown printed to stdout. The gauntlet runs this set against all 4
providers on the frozen model roster.

Noise controls (both on by default):
- Runs with a failure rate above --max-run-failure-rate are excluded entirely:
  those are broken-config experiments (e.g. the rejected prompt-hardening
  variants of Jan 31, 70-82% failure), not sources of hard questions.
- A question must have failed in at least --min-failures run-instances.
  Canaries, canary violations, and bad abstentions are always included.

Usage:
    python scripts/analysis/build_hard_set.py [--output hard_set_question_ids.txt]
        [--min-failures 2] [--max-run-failure-rate 0.5]
"""

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

# Audit logs contain judge-consistency re-grading records with suffixed IDs
# (e.g. simpleqa_4251_consistency_run_2) — same question, re-graded to measure
# judge determinism. Canonicalize so they never count as separate questions.
_QID_RE = re.compile(r"^(simpleqa_\d+)")


def canonical_qid(qid: str):
    m = _QID_RE.match(qid or "")
    return m.group(1) if m else None

CANARY_FILE = "canary_question_ids.txt"
DATASET = "simpleqa-verified/simpleqa_verified_with_kb_check.csv"


def load_gold_in_kb() -> dict:
    """question_id -> gold_in_kb flag from the verified dataset."""
    df = pd.read_csv(DATASET)
    lookup = {}
    for _, row in df.iterrows():
        qid = f"simpleqa_{int(row.get('original_index', 0)):04d}"
        val = row.get("gold_in_kb", True)
        if pd.isna(val):
            lookup[qid] = True
        elif isinstance(val, str):
            lookup[qid] = val.lower() == "true"
        else:
            lookup[qid] = bool(val)
    return lookup


def find_degenerate_runs(max_rate: float) -> set:
    """Runs whose overall failure rate exceeds max_rate (broken configs)."""
    degenerate = set()
    for path in sorted(glob.glob("results/run_*/judge_evaluations.jsonl")):
        run_id = Path(path).parent.name
        total = failed = 0
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += 1
                if any(g == "INCORRECT" for g in (rec.get("grades") or {}).values()):
                    failed += 1
        if total and failed / total > max_rate:
            degenerate.add(run_id)
    return degenerate


def mine_runs(gold_in_kb: dict, skip_runs: set):
    wrong = defaultdict(set)          # qid -> {run_ids}
    bad_abstain = defaultdict(set)
    canary_violation = defaultdict(set)

    for path in sorted(glob.glob("results/run_*/judge_evaluations.jsonl")):
        run_id = Path(path).parent.name
        if run_id in skip_runs:
            continue
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                qid = canonical_qid(rec.get("question_id"))
                if not qid:
                    continue
                grades = rec.get("grades") or {}
                if any(g == "INCORRECT" for g in grades.values()):
                    if gold_in_kb.get(qid, True):
                        wrong[qid].add(run_id)
                    else:
                        # wrong answer on a canary is also a violation
                        canary_violation[qid].add(run_id)

    for path in sorted(glob.glob("results/run_*/abstention_classifications.jsonl")):
        run_id = Path(path).parent.name
        if run_id in skip_runs:
            continue
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                qid = canonical_qid(rec.get("question_id"))
                cls = (rec.get("classifier") or {}).get("classification", "")
                if not qid or not cls:
                    continue
                if cls == "abstention" and gold_in_kb.get(qid, True):
                    bad_abstain[qid].add(run_id)
                elif cls != "abstention" and not gold_in_kb.get(qid, True):
                    canary_violation[qid].add(run_id)

    return wrong, bad_abstain, canary_violation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="hard_set_question_ids.txt")
    ap.add_argument("--min-failures", type=int, default=2,
                    help="min failing run-instances for a wrong answer to qualify")
    ap.add_argument("--max-run-failure-rate", type=float, default=0.5,
                    help="exclude runs failing more than this fraction (broken configs)")
    args = ap.parse_args()

    gold_in_kb = load_gold_in_kb()
    valid_qids = set(gold_in_kb)  # archives include legacy runs with IDs absent from the current dataset
    canaries = set(Path(CANARY_FILE).read_text().split()) & valid_qids
    degenerate = find_degenerate_runs(args.max_run_failure_rate)
    if degenerate:
        print(f"Excluding {len(degenerate)} degenerate runs (>{args.max_run_failure_rate:.0%} failure rate):")
        for r in sorted(degenerate):
            print(f"  {r}")
    wrong, bad_abstain, canary_violation = mine_runs(gold_in_kb, degenerate)

    # Same repeatability bar for both failure classes; canary-related
    # questions are always in (they are the detection mechanism under test)
    repeat_wrong = {q for q, runs in wrong.items() if len(runs) >= args.min_failures}
    repeat_abstain = {q for q, runs in bad_abstain.items() if len(runs) >= args.min_failures}
    hard = (repeat_wrong | repeat_abstain | set(canary_violation) | canaries) & valid_qids
    dropped = (repeat_wrong | repeat_abstain | set(canary_violation)) - valid_qids
    if dropped:
        print(f"Dropped {len(dropped)} stale IDs not in current dataset: {sorted(dropped)}")

    print(f"\nMined {len(glob.glob('results/run_*/judge_evaluations.jsonl')) - len(degenerate)} runs with judge logs")
    print(f"  wrong answers (>= {args.min_failures} runs): {len(repeat_wrong):4d} of {len(wrong)} total questions")
    print(f"  bad abstentions (>= {args.min_failures} runs): {len(repeat_abstain):4d} of {len(bad_abstain)} total questions")
    print(f"  canary violations:        {len(canary_violation):4d} questions")
    print(f"  canaries (always in):     {len(canaries):4d} questions")
    print(f"  HARD SET TOTAL (union):   {len(hard):4d} questions")

    # Most repeatedly-failed questions, for eyeballing
    freq = defaultdict(int)
    for src in (wrong, bad_abstain, canary_violation):
        for qid, runs in src.items():
            freq[qid] += len(runs)
    top = sorted(freq.items(), key=lambda kv: -kv[1])[:10]
    print("\nMost frequently failed across runs:")
    for qid, n in top:
        print(f"  {qid}  ({n} failing run-instances)")

    Path(args.output).write_text("\n".join(sorted(hard)) + "\n")
    print(f"\nWrote {len(hard)} question IDs to {args.output}")


if __name__ == "__main__":
    main()
