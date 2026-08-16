#!/usr/bin/env python3
"""
Non-Determinism Analyzer for CustomGPT Benchmark Runs

Analyzes response variations across benchmark runs to detect:
- Grade changes (same question, different results)
- Response text variations
- Citation/chunk retrieval differences
- Query expansion variations (via MySQL)

Usage:
    # Compare two runs
    python scripts/nondeterminism_analyzer.py \
        --run1 results/run_20260125_225341_787 \
        --run2 results/run_20260127_XXXXXX_XXX

    # Single run determinism check (re-run same questions)
    python scripts/nondeterminism_analyzer.py \
        --run1 results/run_20260127_XXXXXX_XXX \
        --check-internal
"""

import argparse
import json
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def load_provider_requests(run_dir: str, provider: str = "CustomGPT_RAG") -> Dict[str, Dict]:
    """Load provider_requests.jsonl filtered by provider.

    Returns:
        Dict mapping question_id to request data
    """
    requests_path = Path(run_dir) / "provider_requests.jsonl"

    if not requests_path.exists():
        raise FileNotFoundError(f"Not found: {requests_path}")

    requests = {}
    with open(requests_path, 'r') as f:
        for line in f:
            if line.strip():
                try:
                    entry = json.loads(line)
                    if entry.get("provider") == provider:
                        qid = entry.get("question_id")
                        if qid:
                            requests[qid] = entry
                except json.JSONDecodeError:
                    pass

    return requests


def load_judge_evaluations(run_dir: str) -> Dict[str, Dict]:
    """Load judge_evaluations.jsonl indexed by question_id."""
    eval_path = Path(run_dir) / "judge_evaluations.jsonl"

    if not eval_path.exists():
        return {}

    evaluations = {}
    with open(eval_path, 'r') as f:
        for line in f:
            if line.strip():
                try:
                    entry = json.loads(line)
                    qid = entry.get("question_id")
                    if qid:
                        evaluations[qid] = entry
                except json.JSONDecodeError:
                    pass

    return evaluations


def normalize_response(response_text: str) -> str:
    """Normalize response text for comparison.

    Removes whitespace variations, case differences that don't affect meaning.
    """
    if not response_text:
        return ""

    # Remove extra whitespace
    normalized = " ".join(response_text.split())
    # Lowercase for comparison
    normalized = normalized.lower()

    return normalized


def compute_response_hash(response_text: str) -> str:
    """Compute hash of normalized response for quick comparison."""
    normalized = normalize_response(response_text)
    return hashlib.md5(normalized.encode()).hexdigest()[:12]


def extract_citations(request_data: Dict) -> List[str]:
    """Extract citation IDs from request metadata."""
    metadata = request_data.get("metadata", {})
    citations = metadata.get("citations", [])

    if isinstance(citations, list):
        return [str(c.get("id", c) if isinstance(c, dict) else c) for c in citations]
    return []


def analyze_response_variations(
    run1_requests: Dict[str, Dict],
    run2_requests: Dict[str, Dict],
    run1_evals: Dict[str, Dict],
    run2_evals: Dict[str, Dict]
) -> Dict:
    """Analyze variations between two runs.

    Returns detailed analysis of:
    - Response text variations
    - Grade changes
    - Citation differences
    """
    analysis = {
        "total_questions": 0,
        "common_questions": 0,
        "response_variations": [],
        "grade_changes": [],
        "citation_differences": [],
        "deterministic_questions": [],
        "nondeterministic_questions": [],
        "summary": {}
    }

    # Get common question IDs
    run1_qids = set(run1_requests.keys())
    run2_qids = set(run2_requests.keys())
    common_qids = run1_qids & run2_qids

    analysis["total_questions"] = len(run1_qids | run2_qids)
    analysis["common_questions"] = len(common_qids)

    for qid in sorted(common_qids):
        req1 = run1_requests[qid]
        req2 = run2_requests[qid]

        # Get responses (response is a dict with 'content' key)
        resp1_data = req1.get("response", {})
        resp2_data = req2.get("response", {})
        resp1 = resp1_data.get("content", "") if isinstance(resp1_data, dict) else str(resp1_data)
        resp2 = resp2_data.get("content", "") if isinstance(resp2_data, dict) else str(resp2_data)

        # Compute hashes for comparison
        hash1 = compute_response_hash(resp1)
        hash2 = compute_response_hash(resp2)

        # Get grades
        grade1 = run1_evals.get(qid, {}).get("grade", "UNKNOWN")
        grade2 = run2_evals.get(qid, {}).get("grade", "UNKNOWN")

        # Get citations
        citations1 = extract_citations(req1)
        citations2 = extract_citations(req2)

        # Analyze variations
        is_deterministic = True
        variation_reasons = []

        # Check response text variation
        if hash1 != hash2:
            is_deterministic = False
            variation_reasons.append("response_text_different")
            analysis["response_variations"].append({
                "question_id": qid,
                "run1_hash": hash1,
                "run2_hash": hash2,
                "run1_response_preview": resp1[:200] if resp1 else "",
                "run2_response_preview": resp2[:200] if resp2 else ""
            })

        # Check grade change
        if grade1 != grade2:
            is_deterministic = False
            variation_reasons.append("grade_changed")
            analysis["grade_changes"].append({
                "question_id": qid,
                "run1_grade": grade1,
                "run2_grade": grade2,
                "direction": "improved" if "A" in grade2 or "CORRECT" in grade2 else "regressed" if "A" in grade1 or "CORRECT" in grade1 else "lateral"
            })

        # Check citation differences
        if set(citations1) != set(citations2):
            is_deterministic = False
            variation_reasons.append("citations_different")
            analysis["citation_differences"].append({
                "question_id": qid,
                "run1_citations": citations1,
                "run2_citations": citations2,
                "run1_count": len(citations1),
                "run2_count": len(citations2),
                "common": list(set(citations1) & set(citations2)),
                "only_run1": list(set(citations1) - set(citations2)),
                "only_run2": list(set(citations2) - set(citations1))
            })

        # Categorize question
        if is_deterministic:
            analysis["deterministic_questions"].append(qid)
        else:
            analysis["nondeterministic_questions"].append({
                "question_id": qid,
                "reasons": variation_reasons
            })

    # Compute summary
    total = len(common_qids)
    deterministic_count = len(analysis["deterministic_questions"])
    nondeterministic_count = len(analysis["nondeterministic_questions"])

    analysis["summary"] = {
        "total_compared": total,
        "deterministic_count": deterministic_count,
        "nondeterministic_count": nondeterministic_count,
        "determinism_rate": deterministic_count / total if total > 0 else 0,
        "response_variation_count": len(analysis["response_variations"]),
        "grade_change_count": len(analysis["grade_changes"]),
        "citation_difference_count": len(analysis["citation_differences"])
    }

    return analysis


def generate_sql_for_investigation(
    nondeterministic_questions: List[Dict],
    run1_requests: Dict[str, Dict],
    run2_requests: Dict[str, Dict],
    project_id: str = "88141"
) -> str:
    """Generate SQL queries to investigate non-deterministic questions in MySQL."""

    if not nondeterministic_questions:
        return "-- No non-deterministic questions to investigate"

    # Collect all external_ids
    external_ids_run1 = []
    external_ids_run2 = []

    for q in nondeterministic_questions:
        qid = q["question_id"]
        if qid in run1_requests:
            ext_id = run1_requests[qid].get("metadata", {}).get("external_id", "")
            if ext_id:
                external_ids_run1.append(ext_id)
        if qid in run2_requests:
            ext_id = run2_requests[qid].get("metadata", {}).get("external_id", "")
            if ext_id:
                external_ids_run2.append(ext_id)

    sql = f"""-- MySQL Queries for Non-Determinism Investigation
-- Project ID: {project_id}
-- Non-deterministic questions: {len(nondeterministic_questions)}

-- =============================================================================
-- QUERY 1: Compare debug info for non-deterministic questions
-- =============================================================================
SELECT
  ph.external_id,
  ph.user_query,
  JSON_EXTRACT(cdi.debug_info, '$.chatBotOptions.json.rerank') AS rerank,
  JSON_EXTRACT(cdi.debug_info, '$.chatBotOptions.json.model') AS model,
  JSON_LENGTH(JSON_EXTRACT(cdi.debug_info, '$.citations')) AS citation_count,
  LEFT(ph.openai_response, 100) AS response_preview
FROM prompt_histories ph
LEFT JOIN conversation_debug_info cdi ON cdi.prompt_histories_id = ph.id
WHERE ph.project_id = {project_id}
  AND ph.external_id IN ({', '.join([f"'{eid}'" for eid in external_ids_run1[:20]])})
ORDER BY ph.user_query, ph.created_at;

-- =============================================================================
-- QUERY 2: Get full citations with relevance scores
-- =============================================================================
SELECT
  ph.external_id,
  LEFT(ph.user_query, 50) AS question,
  JSON_EXTRACT(cdi.debug_info, '$.citations') AS citations_with_scores
FROM prompt_histories ph
LEFT JOIN conversation_debug_info cdi ON cdi.prompt_histories_id = ph.id
WHERE ph.project_id = {project_id}
  AND ph.external_id IN ({', '.join([f"'{eid}'" for eid in external_ids_run1[:10]])});

-- =============================================================================
-- QUERY 3: Check for query expansion variations (interpretations)
-- =============================================================================
-- Note: Query expansion / semantic keys stored in conversation_debug_info
SELECT
  ph.external_id,
  ph.user_query AS original_query,
  JSON_EXTRACT(cdi.debug_info, '$.interpretation') AS expanded_query,
  JSON_EXTRACT(cdi.debug_info, '$.semanticKeys') AS semantic_keys
FROM prompt_histories ph
LEFT JOIN conversation_debug_info cdi ON cdi.prompt_histories_id = ph.id
WHERE ph.project_id = {project_id}
  AND ph.external_id IN ({', '.join([f"'{eid}'" for eid in (external_ids_run1 + external_ids_run2)[:20]])})
ORDER BY ph.user_query, ph.created_at;

-- =============================================================================
-- Question IDs with non-deterministic behavior
-- =============================================================================
-- {', '.join([q['question_id'] for q in nondeterministic_questions[:20]])}
"""

    return sql


def print_analysis_report(analysis: Dict):
    """Print human-readable analysis report."""
    print("\n" + "=" * 70)
    print("📊 NON-DETERMINISM ANALYSIS REPORT")
    print("=" * 70)

    summary = analysis["summary"]

    print(f"\n📈 Overall Statistics:")
    print(f"   Total questions compared: {summary['total_compared']}")
    print(f"   Deterministic:     {summary['deterministic_count']} ({summary['determinism_rate']*100:.1f}%)")
    print(f"   Non-deterministic: {summary['nondeterministic_count']} ({(1-summary['determinism_rate'])*100:.1f}%)")

    print(f"\n📋 Variation Breakdown:")
    print(f"   Response text differences: {summary['response_variation_count']}")
    print(f"   Grade changes:             {summary['grade_change_count']}")
    print(f"   Citation differences:      {summary['citation_difference_count']}")

    # List non-deterministic questions
    if analysis["nondeterministic_questions"]:
        print(f"\n⚠️ Non-Deterministic Questions ({len(analysis['nondeterministic_questions'])}):")
        for i, q in enumerate(analysis["nondeterministic_questions"][:10]):
            print(f"   {i+1}. {q['question_id']}: {', '.join(q['reasons'])}")
        if len(analysis["nondeterministic_questions"]) > 10:
            print(f"   ... and {len(analysis['nondeterministic_questions']) - 10} more")

    # List grade changes
    if analysis["grade_changes"]:
        print(f"\n📊 Grade Changes ({len(analysis['grade_changes'])}):")
        improved = [g for g in analysis["grade_changes"] if g["direction"] == "improved"]
        regressed = [g for g in analysis["grade_changes"] if g["direction"] == "regressed"]
        print(f"   Improved:  {len(improved)}")
        print(f"   Regressed: {len(regressed)}")
        for g in analysis["grade_changes"][:5]:
            print(f"   - {g['question_id']}: {g['run1_grade']} → {g['run2_grade']} ({g['direction']})")

    # Assessment
    print("\n" + "=" * 70)
    determinism_rate = summary['determinism_rate']
    if determinism_rate >= 0.95:
        print("✅ ASSESSMENT: HIGH DETERMINISM (≥95%)")
        print("   The system shows consistent behavior across runs.")
    elif determinism_rate >= 0.80:
        print("⚠️ ASSESSMENT: MODERATE DETERMINISM (80-95%)")
        print("   Some variation detected. MySQL investigation recommended.")
    else:
        print("❌ ASSESSMENT: LOW DETERMINISM (<80%)")
        print("   Significant variation detected. Root cause analysis required.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze non-determinism in CustomGPT benchmark runs"
    )
    parser.add_argument(
        "--run1",
        type=str,
        required=True,
        help="First run directory (e.g., results/run_20260125_225341_787)"
    )
    parser.add_argument(
        "--run2",
        type=str,
        default=None,
        help="Second run directory for comparison (optional)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="CustomGPT_RAG",
        help="Provider to analyze (default: CustomGPT_RAG)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path"
    )
    parser.add_argument(
        "--project-id",
        type=str,
        default="88141",
        help="CustomGPT project ID for SQL queries (default: 88141)"
    )

    args = parser.parse_args()

    print(f"📂 Loading benchmark data...")
    print(f"   Run 1: {args.run1}")

    # Load run 1 data
    run1_requests = load_provider_requests(args.run1, args.provider)
    run1_evals = load_judge_evaluations(args.run1)
    print(f"   Run 1: {len(run1_requests)} requests, {len(run1_evals)} evaluations")

    # Load run 2 data if provided
    if args.run2:
        print(f"   Run 2: {args.run2}")
        run2_requests = load_provider_requests(args.run2, args.provider)
        run2_evals = load_judge_evaluations(args.run2)
        print(f"   Run 2: {len(run2_requests)} requests, {len(run2_evals)} evaluations")
    else:
        # For single run analysis, compare against itself (should be 100% deterministic)
        print("   ⚠️ No second run provided - single run analysis mode")
        run2_requests = run1_requests
        run2_evals = run1_evals

    # Analyze variations
    print(f"\n🔍 Analyzing response variations...")
    analysis = analyze_response_variations(
        run1_requests, run2_requests,
        run1_evals, run2_evals
    )

    # Print report
    print_analysis_report(analysis)

    # Generate SQL for investigation
    if analysis["nondeterministic_questions"]:
        print("\n📝 MySQL Investigation Queries:")
        sql = generate_sql_for_investigation(
            analysis["nondeterministic_questions"],
            run1_requests, run2_requests,
            args.project_id
        )
        sql_path = args.output.replace('.json', '.sql') if args.output else f"nondeterminism_investigation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sql"
        with open(sql_path, 'w') as f:
            f.write(sql)
        print(f"   Saved to: {sql_path}")

    # Save JSON output
    output_path = args.output or f"nondeterminism_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\n✅ Analysis saved to: {output_path}")


if __name__ == "__main__":
    main()
