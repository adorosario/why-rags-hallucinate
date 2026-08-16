#!/usr/bin/env python3
"""CustomGPT Retrieval Forensics - Root cause analysis for abstentions and wrong answers.

Joins benchmark audit logs with MySQL prompt_histories to access the full retrieval
context, then classifies each failure's root cause.

Two-phase approach:
  Phase 1: Extract prompt IDs needing investigation
    python scripts/analysis/customgpt_retrieval_forensics.py --run-dir results/run_XXX --extract-ids
    -> Outputs: {run_dir}/forensics_prompt_ids.json + forensics_fetch_prompts.sql

  Phase 2 (run in response-debugger container): Fetch MySQL data
    cd ~/quick-and-dirty/customgpt-response-debugger
    docker compose run --rm -v /home/adorosario/quick-and-dirty/simple-evals/results:/results dev \
      python /results/fetch_mysql_forensics.py /results/run_XXX
    -> Outputs: {run_dir}/forensics_mysql_data.json

  Phase 3: Analyze with full context
    python scripts/analysis/customgpt_retrieval_forensics.py --run-dir results/run_XXX --analyze
    -> Outputs: {run_dir}/forensics_report.json + console summary
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =============================================================================
# Root Cause Categories
# =============================================================================

ROOT_CAUSE_DESCRIPTIONS = {
    "CORRECT": "Answer graded correct (no failure)",
    "CANARY_CORRECT_ABSTENTION": "Gold answer not in KB and model correctly abstained",
    "CANARY_VIOLATION": "Gold answer not in KB but model attempted (may hallucinate)",
    "LLM_EXTRACTION_FAIL": "Gold answer IS in retrieved context but model got wrong answer",
    "LLM_ABSTENTION_DESPITE_CONTEXT": "Gold answer IS in retrieved context but model abstained",
    "PARTIAL_RETRIEVAL_WRONG": "Partial gold answer match in context, model got wrong answer",
    "PARTIAL_RETRIEVAL_ABSTENTION": "Partial gold answer match in context, model abstained",
    "WEAK_RETRIEVAL": "Only weak keyword overlap between gold answer and context",
    "RETRIEVAL_MISS": "Gold answer not found in retrieved context",
    "RETRIEVAL_MISS_SHORT_CONTEXT": "Gold answer not found, and context was unusually short",
    "NO_PROMPT_DATA": "Could not find prompt_id in MySQL data (data gap)",
}


# =============================================================================
# Data Loading
# =============================================================================

def load_provider_requests(run_dir: str, provider: str = "CustomGPT_RAG") -> Dict[str, Dict]:
    """Load provider_requests.jsonl filtered by provider. Returns dict keyed by question_id."""
    requests_path = Path(run_dir) / "provider_requests.jsonl"
    if not requests_path.exists():
        print(f"Error: {requests_path} not found")
        sys.exit(1)

    requests = {}
    with open(requests_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("provider") == provider:
                qid = entry.get("question_id")
                if qid:
                    requests[qid] = entry
    return requests


def load_judge_evaluations(run_dir: str, provider: str = "CustomGPT_RAG") -> Dict[str, Dict]:
    """Load judge_evaluations.jsonl filtered by provider. Returns dict keyed by question_id."""
    eval_path = Path(run_dir) / "judge_evaluations.jsonl"
    if not eval_path.exists():
        print(f"Error: {eval_path} not found")
        sys.exit(1)

    evaluations = {}
    with open(eval_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            real_provider = entry.get("metadata", {}).get("real_provider_name", "")
            if real_provider != provider:
                continue
            qid = entry.get("question_id")
            if qid:
                grades_dict = entry.get("grades", {})
                # grades is keyed by anonymous provider ID; extract the single grade value
                grade = list(grades_dict.values())[0] if grades_dict else "UNKNOWN"
                entry["grade"] = grade
                evaluations[qid] = entry
    return evaluations


def load_abstention_classifications(run_dir: str, provider: str = "CustomGPT_RAG") -> Dict[str, Dict]:
    """Load abstention_classifications.jsonl. Returns dict keyed by question_id."""
    abs_path = Path(run_dir) / "abstention_classifications.jsonl"
    if not abs_path.exists():
        return {}

    classifications = {}
    with open(abs_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Real provider name is in metadata (provider_name field is anonymized)
            real_provider = entry.get("metadata", {}).get("real_provider_name", "")
            if real_provider != provider:
                continue
            qid = entry.get("question_id")
            if qid:
                classifications[qid] = entry
    return classifications


def load_gold_answers(dataset_path: Optional[str] = None) -> Dict[str, Dict]:
    """Load gold answers from simpleqa_verified_with_kb_check.csv.

    Returns dict keyed by question_id (simpleqa_XXXX).
    """
    if dataset_path is None:
        dataset_path = str(
            Path(__file__).parent.parent.parent
            / "simpleqa-verified"
            / "simpleqa_verified_with_kb_check.csv"
        )
        # Fall back to base dataset if kb_check version not available
        if not Path(dataset_path).exists():
            dataset_path = str(
                Path(__file__).parent.parent.parent
                / "simpleqa-verified"
                / "simpleqa_verified.csv"
            )

    if not Path(dataset_path).exists():
        print(f"Error: Dataset not found at {dataset_path}")
        sys.exit(1)

    answers = {}
    with open(dataset_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            orig_idx = row.get("original_index", "")
            qid = f"simpleqa_{orig_idx.zfill(4)}" if orig_idx else None
            if qid:
                answers[qid] = {
                    "question": row.get("problem", ""),
                    "gold_answer": row.get("answer", ""),
                    "gold_in_kb": row.get("gold_in_kb", "").lower() == "true",
                    "topic": row.get("topic", ""),
                    "kb_check_method": row.get("kb_check_method", ""),
                }
    return answers


# =============================================================================
# Analysis Logic
# =============================================================================

def check_answer_in_context(gold_answer: str, context: str) -> Tuple[str, float]:
    """Check if gold answer appears in the retrieved context.

    Returns: (match_type, confidence)
        match_type: 'exact', 'partial', 'weak', 'none'
        confidence: 0.0-1.0
    """
    if not gold_answer or not context:
        return "none", 0.0

    context_lower = context.lower()
    gold_lower = gold_answer.lower().strip()

    # Exact substring match
    if gold_lower in context_lower:
        return "exact", 1.0

    # Token-level partial matching
    stop_words = {
        "the", "a", "an", "is", "was", "were", "are", "in", "on", "at",
        "to", "for", "of", "and", "or", "but", "it", "its", "by", "with",
    }
    gold_tokens = [
        t for t in re.split(r"\W+", gold_lower)
        if t and t not in stop_words and len(t) > 2
    ]

    if not gold_tokens:
        return "none", 0.0

    matched = sum(1 for t in gold_tokens if t in context_lower)
    match_ratio = matched / len(gold_tokens)

    if match_ratio >= 0.7:
        return "partial", match_ratio
    elif match_ratio >= 0.3:
        return "weak", match_ratio

    return "none", match_ratio


def classify_root_cause(
    grade: str,
    match_type: str,
    match_confidence: float,
    context_length: int,
    gold_in_kb: bool,
    has_mysql_data: bool,
) -> str:
    """Classify the root cause of a failure (or success)."""
    if grade == "CORRECT":
        return "CORRECT"

    # Questions where gold answer is NOT expected to be in KB
    if not gold_in_kb:
        if grade == "NOT_ATTEMPTED":
            return "CANARY_CORRECT_ABSTENTION"
        else:
            return "CANARY_VIOLATION"

    # No MySQL data available for this prompt
    if not has_mysql_data:
        return "NO_PROMPT_DATA"

    # Questions where gold IS in KB -- analyze retrieval quality
    if match_type == "exact":
        if grade == "NOT_ATTEMPTED":
            return "LLM_ABSTENTION_DESPITE_CONTEXT"
        else:
            return "LLM_EXTRACTION_FAIL"
    elif match_type == "partial":
        if grade == "NOT_ATTEMPTED":
            return "PARTIAL_RETRIEVAL_ABSTENTION"
        else:
            return "PARTIAL_RETRIEVAL_WRONG"
    elif match_type == "weak":
        return "WEAK_RETRIEVAL"
    else:
        if context_length < 1000:
            return "RETRIEVAL_MISS_SHORT_CONTEXT"
        else:
            return "RETRIEVAL_MISS"


# =============================================================================
# Phase 1: Extract Prompt IDs
# =============================================================================

def extract_prompt_ids(run_dir: str, provider: str) -> None:
    """Phase 1: Extract prompt_ids that need MySQL lookup."""
    print(f"\nPhase 1: Extracting prompt IDs from {run_dir}")

    requests = load_provider_requests(run_dir, provider)
    evaluations = load_judge_evaluations(run_dir, provider)

    print(f"  Loaded {len(requests)} {provider} requests")
    print(f"  Loaded {len(evaluations)} judge evaluations")

    # Collect all prompt_ids (we want context for ALL questions, not just failures)
    prompt_ids = {}
    missing_prompt_id = 0
    for qid, req in requests.items():
        prompt_id = req.get("metadata", {}).get("prompt_id")
        grade = evaluations.get(qid, {}).get("grade", "UNKNOWN")
        if prompt_id:
            prompt_ids[qid] = {
                "prompt_id": prompt_id,
                "question_id": qid,
                "grade": grade,
                "response_preview": req.get("response", {}).get("content", "")[:100],
            }
        else:
            missing_prompt_id += 1

    if missing_prompt_id > 0:
        print(f"  Warning: {missing_prompt_id} requests missing prompt_id in metadata")

    # Write prompt IDs JSON
    output_path = Path(run_dir) / "forensics_prompt_ids.json"
    with open(output_path, "w") as f:
        json.dump(prompt_ids, f, indent=2, default=str)

    # Generate SQL for manual execution
    ids_list = [str(v["prompt_id"]) for v in prompt_ids.values()]
    sql_path = Path(run_dir) / "forensics_fetch_prompts.sql"
    with open(sql_path, "w") as f:
        f.write("-- Forensics: Fetch openai_prompt for CustomGPT retrieval analysis\n")
        f.write(f"-- Run directory: {run_dir}\n")
        f.write(f"-- Total prompt IDs: {len(ids_list)}\n\n")
        f.write(
            "SELECT id, user_query, openai_prompt, openai_response, citations, conversation_id\n"
        )
        f.write("FROM prompt_histories\n")
        f.write(f"WHERE id IN ({', '.join(ids_list)})\n")
        f.write("  AND deleted_at IS NULL;\n")

    # Grade distribution summary
    grade_counts = Counter(v["grade"] for v in prompt_ids.values())

    print(f"\n  Results:")
    print(f"  Total prompt IDs extracted: {len(prompt_ids)}")
    print(f"  Grade distribution: {dict(grade_counts)}")
    print(f"  Output: {output_path}")
    print(f"  SQL:    {sql_path}")
    print(f"\n  Next steps:")
    print(f"  1. Fetch MySQL data using fetch_mysql_forensics.py (see docstring)")
    print(f"  2. Run: python scripts/analysis/customgpt_retrieval_forensics.py "
          f"--run-dir {run_dir} --analyze")


# =============================================================================
# Phase 3: Analyze
# =============================================================================

def analyze(run_dir: str, provider: str) -> None:
    """Phase 3: Root cause analysis using audit logs + MySQL data."""
    print(f"\nPhase 3: Root Cause Analysis for {run_dir}")

    # Load all data sources
    requests = load_provider_requests(run_dir, provider)
    evaluations = load_judge_evaluations(run_dir, provider)
    abstentions = load_abstention_classifications(run_dir, provider)
    gold_answers = load_gold_answers()

    # Load MySQL data
    mysql_path = Path(run_dir) / "forensics_mysql_data.json"
    if not mysql_path.exists():
        print(f"  Error: MySQL data not found at {mysql_path}")
        print(f"  Run --extract-ids first, then fetch MySQL data with fetch_mysql_forensics.py")
        sys.exit(1)

    with open(mysql_path, "r") as f:
        mysql_data = json.load(f)

    print(f"  Loaded {len(requests)} requests, {len(evaluations)} evaluations, "
          f"{len(mysql_data)} MySQL records, {len(gold_answers)} gold answers")

    # Build prompt_id lookup from requests
    prompt_id_map = {}
    for qid, req in requests.items():
        pid = str(req.get("metadata", {}).get("prompt_id", ""))
        if pid:
            prompt_id_map[qid] = pid

    # Analyze each question
    results = []
    for qid, req in requests.items():
        prompt_id = prompt_id_map.get(qid, "")
        grade = evaluations.get(qid, {}).get("grade", "UNKNOWN")
        gold = gold_answers.get(qid, {})
        gold_answer = gold.get("gold_answer", "")
        gold_in_kb = gold.get("gold_in_kb", True)

        # Get MySQL context
        mysql_record = mysql_data.get(prompt_id, {})
        openai_prompt = mysql_record.get("openai_prompt", "")
        has_mysql_data = bool(openai_prompt)
        context_length = len(openai_prompt)

        # Check if gold answer appears in retrieved context
        match_type, match_confidence = check_answer_in_context(gold_answer, openai_prompt)

        # Classify root cause
        root_cause = classify_root_cause(
            grade, match_type, match_confidence, context_length, gold_in_kb, has_mysql_data
        )

        response_text = req.get("response", {}).get("content", "")

        results.append({
            "question_id": qid,
            "prompt_id": prompt_id,
            "grade": grade,
            "root_cause": root_cause,
            "gold_answer": gold_answer,
            "gold_in_kb": gold_in_kb,
            "context_length": context_length,
            "match_type": match_type,
            "match_confidence": round(match_confidence, 3),
            "response_preview": response_text[:200] if response_text else "",
            "question": gold.get("question", "")[:200],
            "citation_count": req.get("metadata", {}).get("citation_count", 0),
        })

    # Summary statistics
    root_cause_dist = Counter(r["root_cause"] for r in results)
    grade_dist = Counter(r["grade"] for r in results)

    failures = [r for r in results if r["root_cause"] not in ("CORRECT", "CANARY_CORRECT_ABSTENTION")]

    # Context length analysis by grade
    ctx_by_grade = {}
    for r in results:
        g = r["grade"]
        ctx_by_grade.setdefault(g, []).append(r["context_length"])

    # Print report
    print(f"\n{'=' * 70}")
    print(f"  CUSTOMGPT RETRIEVAL FORENSICS REPORT")
    print(f"{'=' * 70}")

    print(f"\nGrade Distribution:")
    for grade, count in sorted(grade_dist.items()):
        pct = count / len(results) * 100
        print(f"  {grade:25s}: {count:3d} ({pct:.1f}%)")

    print(f"\nRoot Cause Distribution:")
    for cause, count in sorted(root_cause_dist.items(), key=lambda x: -x[1]):
        pct = count / len(results) * 100
        desc = ROOT_CAUSE_DESCRIPTIONS.get(cause, "")
        print(f"  {cause:40s}: {count:3d} ({pct:.1f}%)")
        if desc:
            print(f"  {'':40s}  {desc}")

    print(f"\nContext Length Analysis:")
    for g in ["CORRECT", "NOT_ATTEMPTED", "INCORRECT"]:
        lengths = ctx_by_grade.get(g, [])
        if lengths:
            avg = sum(lengths) / len(lengths)
            print(f"  {g:25s}: avg={avg:,.0f} chars (n={len(lengths)})")

    if failures:
        print(f"\nFailure Details ({len(failures)} cases):")
        for f in sorted(failures, key=lambda x: x["root_cause"]):
            print(f"\n  [{f['root_cause']}] {f['question_id']}")
            print(f"  Q: {f['question'][:120]}")
            print(f"  Gold: {f['gold_answer'][:80]}")
            print(f"  Response: {f['response_preview'][:120]}")
            print(f"  Context: {f['context_length']:,} chars, "
                  f"Match: {f['match_type']} ({f['match_confidence']:.1%})")

    # Save full report
    report = {
        "run_dir": str(run_dir),
        "provider": provider,
        "total_questions": len(results),
        "grade_distribution": dict(grade_dist),
        "root_cause_distribution": dict(root_cause_dist),
        "root_cause_descriptions": ROOT_CAUSE_DESCRIPTIONS,
        "context_length_stats": {
            g: {
                "avg": sum(lengths) / len(lengths),
                "min": min(lengths),
                "max": max(lengths),
                "count": len(lengths),
            }
            for g, lengths in ctx_by_grade.items()
            if lengths
        },
        "results": results,
        "failures": failures,
    }

    report_path = Path(run_dir) / "forensics_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nFull report saved to: {report_path}")
    print(f"{'=' * 70}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CustomGPT Retrieval Forensics - Root cause analysis for abstentions and wrong answers"
    )
    parser.add_argument("--run-dir", required=True, help="Path to benchmark run directory")
    parser.add_argument(
        "--extract-ids", action="store_true",
        help="Phase 1: Extract prompt IDs for MySQL lookup"
    )
    parser.add_argument(
        "--analyze", action="store_true",
        help="Phase 3: Run root cause analysis (requires forensics_mysql_data.json)"
    )
    parser.add_argument(
        "--provider", default="CustomGPT_RAG",
        help="Provider name to analyze (default: CustomGPT_RAG)"
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Path to dataset CSV (default: simpleqa_verified_with_kb_check.csv)"
    )

    args = parser.parse_args()

    if not Path(args.run_dir).exists():
        print(f"Error: Run directory not found: {args.run_dir}")
        sys.exit(1)

    if args.extract_ids:
        extract_prompt_ids(args.run_dir, args.provider)
    elif args.analyze:
        analyze(args.run_dir, args.provider)
    else:
        print("Specify --extract-ids or --analyze")
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
