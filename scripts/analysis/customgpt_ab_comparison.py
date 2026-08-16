#!/usr/bin/env python3
"""
CustomGPT A/B Comparison Tool

Compares BEFORE and AFTER benchmark runs to analyze the impact of configuration changes:
1. Cohere re-ranking enabled
2. Model changed to claude-sonnet-4.5

Generates:
- Delta metrics (quality score, volume score, abstention rate)
- Question-level analysis (improvements, regressions, stable)
- Statistical significance tests
- HTML comparison report

Usage:
    python scripts/customgpt_ab_comparison.py \
        --before-run 20260125_225341_787 \
        --after-run 20260127_XXXXXX_XXX
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️ scipy not installed - statistical tests will be skipped")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types."""
    def default(self, obj):
        if HAS_NUMPY:
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.bool_):
                return bool(obj)
        return super().default(obj)


def load_benchmark_results(run_dir: str) -> Dict:
    """Load quality_benchmark_results.json from a run directory."""
    results_path = Path(run_dir) / "quality_benchmark_results.json"

    if not results_path.exists():
        raise FileNotFoundError(f"Results not found: {results_path}")

    with open(results_path, 'r') as f:
        return json.load(f)


def load_judge_evaluations(run_dir: str, provider: str = "CustomGPT_RAG") -> Dict[str, Dict]:
    """Load judge_evaluations.jsonl indexed by question_id for a specific provider.

    Returns:
        Dict mapping question_id to evaluation result with extracted grade
    """
    eval_path = Path(run_dir) / "judge_evaluations.jsonl"

    if not eval_path.exists():
        print(f"⚠️ Warning: {eval_path} not found")
        return {}

    evaluations = {}
    with open(eval_path, 'r') as f:
        for line in f:
            if line.strip():
                try:
                    entry = json.loads(line)
                    # Filter by provider using metadata.real_provider_name
                    real_provider = entry.get("metadata", {}).get("real_provider_name", "")
                    if real_provider != provider:
                        continue

                    qid = entry.get("question_id")
                    if qid:
                        # Extract grade from grades dict (structure: {"Provider_01": "CORRECT"})
                        grades_dict = entry.get("grades", {})
                        # Get first grade value
                        grade = list(grades_dict.values())[0] if grades_dict else ""
                        entry["grade"] = grade  # Add flattened grade for easier access
                        evaluations[qid] = entry
                except json.JSONDecodeError:
                    pass

    # Also load abstentions from abstention_classifications.jsonl
    abstention_path = Path(run_dir) / "abstention_classifications.jsonl"
    if abstention_path.exists():
        with open(abstention_path, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        entry = json.loads(line)
                        # Filter by provider
                        real_provider = entry.get("metadata", {}).get("real_provider_name", "")
                        if real_provider != provider:
                            continue

                        qid = entry.get("question_id")
                        classification = entry.get("classifier", {}).get("classification", "")
                        if qid and classification == "abstention":
                            # If question is classified as abstention and not already in evaluations
                            if qid not in evaluations:
                                evaluations[qid] = {"grade": "NOT_ATTEMPTED", "question_id": qid}
                    except json.JSONDecodeError:
                        pass

    return evaluations


def load_provider_requests(run_dir: str, provider: str = "CustomGPT_RAG") -> Dict[str, Dict]:
    """Load provider_requests.jsonl filtered by provider.

    Returns:
        Dict mapping question_id to request data
    """
    requests_path = Path(run_dir) / "provider_requests.jsonl"

    if not requests_path.exists():
        print(f"⚠️ Warning: {requests_path} not found")
        return {}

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


def get_customgpt_metrics(results: Dict) -> Optional[Dict]:
    """Extract CustomGPT_RAG metrics from benchmark results."""
    for result in results.get("results", []):
        if result.get("sampler_name") == "CustomGPT_RAG":
            return result.get("metrics", {})
    return None


def compute_question_level_diff(
    before_evals: Dict[str, Dict],
    after_evals: Dict[str, Dict]
) -> Dict[str, List[str]]:
    """Compare question-level results between BEFORE and AFTER.

    Returns:
        Dict with keys: improved, regressed, stable, new_questions, missing_questions
    """
    result = {
        "improved": [],       # abstain/wrong -> correct
        "regressed": [],      # correct -> abstain/wrong
        "stable_correct": [], # correct -> correct
        "stable_wrong": [],   # wrong -> wrong
        "stable_abstain": [], # abstain -> abstain
        "new_questions": [],  # only in AFTER
        "missing_questions": [], # only in BEFORE
        "grade_changes": [],  # any grade change with details
    }

    # Get all question IDs from both runs
    before_qids = set(before_evals.keys())
    after_qids = set(after_evals.keys())

    common_qids = before_qids & after_qids
    result["new_questions"] = list(after_qids - before_qids)
    result["missing_questions"] = list(before_qids - after_qids)

    # Compare grades for common questions
    for qid in common_qids:
        before_grade = before_evals[qid].get("grade", "").upper()
        after_grade = after_evals[qid].get("grade", "").upper()

        # Normalize grades - use exact matching to avoid substring issues
        # "CORRECT" should not match "INCORRECT", "A" should not match "NOT_ATTEMPTED"
        before_correct = before_grade == "CORRECT" or before_grade == "A"
        before_wrong = before_grade == "INCORRECT" or before_grade == "B"
        before_abstain = before_grade == "NOT_ATTEMPTED" or before_grade == ""

        after_correct = after_grade == "CORRECT" or after_grade == "A"
        after_wrong = after_grade == "INCORRECT" or after_grade == "B"
        after_abstain = after_grade == "NOT_ATTEMPTED" or after_grade == ""

        # Categorize change
        if before_correct and after_correct:
            result["stable_correct"].append(qid)
        elif before_wrong and after_wrong:
            result["stable_wrong"].append(qid)
        elif before_abstain and after_abstain:
            result["stable_abstain"].append(qid)
        elif (before_wrong or before_abstain) and after_correct:
            result["improved"].append(qid)
            result["grade_changes"].append({
                "question_id": qid,
                "before": before_grade,
                "after": after_grade,
                "direction": "improved"
            })
        elif before_correct and (after_wrong or after_abstain):
            result["regressed"].append(qid)
            result["grade_changes"].append({
                "question_id": qid,
                "before": before_grade,
                "after": after_grade,
                "direction": "regressed"
            })
        else:
            # Other changes (wrong->abstain, abstain->wrong)
            result["grade_changes"].append({
                "question_id": qid,
                "before": before_grade,
                "after": after_grade,
                "direction": "lateral"
            })

    return result


def compute_statistical_significance(
    before_metrics: Dict,
    after_metrics: Dict
) -> Dict[str, Dict]:
    """Compute statistical significance of metric changes.

    Returns:
        Dict with test results for each metric comparison
    """
    results = {}

    if not HAS_SCIPY:
        return {"error": "scipy not installed - statistical tests skipped"}

    # Chi-square test for grade distribution
    before_counts = [
        before_metrics.get("n_correct", 0),
        before_metrics.get("n_incorrect", 0),
        before_metrics.get("n_not_attempted", 0)
    ]
    after_counts = [
        after_metrics.get("n_correct", 0),
        after_metrics.get("n_incorrect", 0),
        after_metrics.get("n_not_attempted", 0)
    ]

    try:
        chi2, p_value = stats.chisquare(after_counts, f_exp=before_counts)
        results["grade_distribution_chi2"] = {
            "chi2_statistic": chi2,
            "p_value": p_value,
            "significant": p_value < 0.05,
            "interpretation": "Significant difference in grade distribution" if p_value < 0.05 else "No significant difference"
        }
    except Exception as e:
        results["grade_distribution_chi2"] = {"error": str(e)}

    return results


def compute_delta_metrics(before: Dict, after: Dict) -> Dict:
    """Compute delta between BEFORE and AFTER metrics."""
    delta = {}

    # Key metrics to compare
    metrics = [
        "quality_score", "volume_score", "attempted_rate",
        "accuracy_given_attempted", "abstention_rate",
        "n_correct", "n_incorrect", "n_not_attempted",
        "provider_latency_avg_ms", "total_cost_usd"
    ]

    for metric in metrics:
        before_val = before.get(metric, 0) or 0
        after_val = after.get(metric, 0) or 0

        # Compute delta
        delta_val = after_val - before_val

        # Compute percentage change (avoid division by zero)
        if before_val != 0:
            pct_change = (delta_val / abs(before_val)) * 100
        else:
            pct_change = 0 if delta_val == 0 else float('inf')

        delta[metric] = {
            "before": before_val,
            "after": after_val,
            "delta": delta_val,
            "pct_change": pct_change
        }

    return delta


def generate_comparison_report_html(
    before_run_id: str,
    after_run_id: str,
    before_metrics: Dict,
    after_metrics: Dict,
    delta_metrics: Dict,
    question_diff: Dict,
    stats_results: Dict,
    output_path: str
):
    """Generate HTML comparison report."""

    # Calculate summary stats
    total_questions = len(question_diff.get("stable_correct", [])) + \
                     len(question_diff.get("stable_wrong", [])) + \
                     len(question_diff.get("stable_abstain", [])) + \
                     len(question_diff.get("improved", [])) + \
                     len(question_diff.get("regressed", []))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CustomGPT A/B Comparison Report</title>
    <style>
        :root {{
            --primary: #1a1a2e;
            --accent: #e94560;
            --success: #0f9d58;
            --warning: #f9ab00;
            --danger: #ea4335;
            --bg: #f8f9fa;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: var(--primary);
            background: var(--bg);
            margin: 0;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1, h2, h3 {{
            color: var(--primary);
        }}
        .header {{
            background: linear-gradient(135deg, var(--primary), #16213e);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: white;
            margin: 0;
        }}
        .config-changes {{
            background: #fff3cd;
            border: 1px solid #ffc107;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
        }}
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .card {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .card h3 {{
            margin-top: 0;
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
        }}
        .card .value {{
            font-size: 2.5em;
            font-weight: bold;
            color: var(--primary);
        }}
        .card .delta {{
            font-size: 1.2em;
            margin-top: 5px;
        }}
        .positive {{
            color: var(--success);
        }}
        .negative {{
            color: var(--danger);
        }}
        .neutral {{
            color: #666;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: var(--primary);
            color: white;
            font-weight: 600;
        }}
        tr:hover {{
            background: #f5f5f5;
        }}
        .section {{
            margin: 30px 0;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 600;
        }}
        .badge-improved {{
            background: #d4edda;
            color: #155724;
        }}
        .badge-regressed {{
            background: #f8d7da;
            color: #721c24;
        }}
        .badge-stable {{
            background: #e2e3e5;
            color: #383d41;
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>CustomGPT A/B Comparison Report</h1>
            <p>Configuration Changes Impact Analysis</p>
            <p style="opacity: 0.8;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <div class="config-changes">
            <h3>Configuration Changes Tested</h3>
            <ul>
                <li><strong>Cohere Re-ranking:</strong> Enabled ("highest relevance" in intelligence tab)</li>
                <li><strong>Interpreter Model:</strong> Changed to claude-sonnet-4.5</li>
            </ul>
            <p><strong>BEFORE Run:</strong> {before_run_id}</p>
            <p><strong>AFTER Run:</strong> {after_run_id}</p>
        </div>

        <div class="summary-cards">
            <div class="card">
                <h3>Quality Score</h3>
                <div class="value">{after_metrics.get('quality_score', 0):.2f}</div>
                <div class="delta {'positive' if delta_metrics['quality_score']['delta'] > 0 else 'negative' if delta_metrics['quality_score']['delta'] < 0 else 'neutral'}">
                    {'+' if delta_metrics['quality_score']['delta'] > 0 else ''}{delta_metrics['quality_score']['delta']:.2f}
                    ({'+' if delta_metrics['quality_score']['pct_change'] > 0 else ''}{delta_metrics['quality_score']['pct_change']:.1f}%)
                </div>
            </div>
            <div class="card">
                <h3>Volume Score</h3>
                <div class="value">{after_metrics.get('volume_score', 0):.2f}</div>
                <div class="delta {'positive' if delta_metrics['volume_score']['delta'] > 0 else 'negative' if delta_metrics['volume_score']['delta'] < 0 else 'neutral'}">
                    {'+' if delta_metrics['volume_score']['delta'] > 0 else ''}{delta_metrics['volume_score']['delta']:.2f}
                    ({'+' if delta_metrics['volume_score']['pct_change'] > 0 else ''}{delta_metrics['volume_score']['pct_change']:.1f}%)
                </div>
            </div>
            <div class="card">
                <h3>Correct Answers</h3>
                <div class="value">{after_metrics.get('n_correct', 0)}</div>
                <div class="delta {'positive' if delta_metrics['n_correct']['delta'] > 0 else 'negative' if delta_metrics['n_correct']['delta'] < 0 else 'neutral'}">
                    {'+' if delta_metrics['n_correct']['delta'] > 0 else ''}{delta_metrics['n_correct']['delta']}
                    (was {before_metrics.get('n_correct', 0)})
                </div>
            </div>
            <div class="card">
                <h3>Abstention Rate</h3>
                <div class="value">{after_metrics.get('abstention_rate', 0)*100:.0f}%</div>
                <div class="delta {'positive' if delta_metrics['abstention_rate']['delta'] < 0 else 'negative' if delta_metrics['abstention_rate']['delta'] > 0 else 'neutral'}">
                    {'+' if delta_metrics['abstention_rate']['delta'] > 0 else ''}{delta_metrics['abstention_rate']['delta']*100:.1f}%
                    (was {before_metrics.get('abstention_rate', 0)*100:.0f}%)
                </div>
            </div>
        </div>

        <div class="section">
            <h2>Detailed Metrics Comparison</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>BEFORE</th>
                    <th>AFTER</th>
                    <th>Delta</th>
                    <th>% Change</th>
                </tr>
                <tr>
                    <td>Quality Score</td>
                    <td>{delta_metrics['quality_score']['before']:.3f}</td>
                    <td>{delta_metrics['quality_score']['after']:.3f}</td>
                    <td class="{'positive' if delta_metrics['quality_score']['delta'] > 0 else 'negative' if delta_metrics['quality_score']['delta'] < 0 else ''}">{'+' if delta_metrics['quality_score']['delta'] > 0 else ''}{delta_metrics['quality_score']['delta']:.3f}</td>
                    <td>{'+' if delta_metrics['quality_score']['pct_change'] > 0 else ''}{delta_metrics['quality_score']['pct_change']:.1f}%</td>
                </tr>
                <tr>
                    <td>Volume Score</td>
                    <td>{delta_metrics['volume_score']['before']:.3f}</td>
                    <td>{delta_metrics['volume_score']['after']:.3f}</td>
                    <td class="{'positive' if delta_metrics['volume_score']['delta'] > 0 else 'negative' if delta_metrics['volume_score']['delta'] < 0 else ''}">{'+' if delta_metrics['volume_score']['delta'] > 0 else ''}{delta_metrics['volume_score']['delta']:.3f}</td>
                    <td>{'+' if delta_metrics['volume_score']['pct_change'] > 0 else ''}{delta_metrics['volume_score']['pct_change']:.1f}%</td>
                </tr>
                <tr>
                    <td>Correct</td>
                    <td>{int(delta_metrics['n_correct']['before'])}</td>
                    <td>{int(delta_metrics['n_correct']['after'])}</td>
                    <td class="{'positive' if delta_metrics['n_correct']['delta'] > 0 else 'negative' if delta_metrics['n_correct']['delta'] < 0 else ''}">{'+' if delta_metrics['n_correct']['delta'] > 0 else ''}{int(delta_metrics['n_correct']['delta'])}</td>
                    <td>{'+' if delta_metrics['n_correct']['pct_change'] > 0 else ''}{delta_metrics['n_correct']['pct_change']:.1f}%</td>
                </tr>
                <tr>
                    <td>Incorrect</td>
                    <td>{int(delta_metrics['n_incorrect']['before'])}</td>
                    <td>{int(delta_metrics['n_incorrect']['after'])}</td>
                    <td class="{'positive' if delta_metrics['n_incorrect']['delta'] < 0 else 'negative' if delta_metrics['n_incorrect']['delta'] > 0 else ''}">{'+' if delta_metrics['n_incorrect']['delta'] > 0 else ''}{int(delta_metrics['n_incorrect']['delta'])}</td>
                    <td>{'+' if delta_metrics['n_incorrect']['pct_change'] > 0 else ''}{delta_metrics['n_incorrect']['pct_change']:.1f}%</td>
                </tr>
                <tr>
                    <td>Abstentions</td>
                    <td>{int(delta_metrics['n_not_attempted']['before'])}</td>
                    <td>{int(delta_metrics['n_not_attempted']['after'])}</td>
                    <td class="{'positive' if delta_metrics['n_not_attempted']['delta'] < 0 else 'negative' if delta_metrics['n_not_attempted']['delta'] > 0 else ''}">{'+' if delta_metrics['n_not_attempted']['delta'] > 0 else ''}{int(delta_metrics['n_not_attempted']['delta'])}</td>
                    <td>{'+' if delta_metrics['n_not_attempted']['pct_change'] > 0 else ''}{delta_metrics['n_not_attempted']['pct_change']:.1f}%</td>
                </tr>
                <tr>
                    <td>Avg Latency (ms)</td>
                    <td>{delta_metrics['provider_latency_avg_ms']['before']:.0f}</td>
                    <td>{delta_metrics['provider_latency_avg_ms']['after']:.0f}</td>
                    <td>{'+' if delta_metrics['provider_latency_avg_ms']['delta'] > 0 else ''}{delta_metrics['provider_latency_avg_ms']['delta']:.0f}</td>
                    <td>{'+' if delta_metrics['provider_latency_avg_ms']['pct_change'] > 0 else ''}{delta_metrics['provider_latency_avg_ms']['pct_change']:.1f}%</td>
                </tr>
            </table>
        </div>

        <div class="section">
            <h2>Question-Level Changes</h2>
            <div class="summary-cards">
                <div class="card">
                    <h3>Improved</h3>
                    <div class="value positive">{len(question_diff.get('improved', []))}</div>
                    <p>Questions that got better</p>
                </div>
                <div class="card">
                    <h3>Regressed</h3>
                    <div class="value negative">{len(question_diff.get('regressed', []))}</div>
                    <p>Questions that got worse</p>
                </div>
                <div class="card">
                    <h3>Stable</h3>
                    <div class="value neutral">{len(question_diff.get('stable_correct', [])) + len(question_diff.get('stable_wrong', [])) + len(question_diff.get('stable_abstain', []))}</div>
                    <p>No change in grade</p>
                </div>
            </div>

            {'<h3>Grade Changes</h3><table><tr><th>Question ID</th><th>BEFORE</th><th>AFTER</th><th>Direction</th></tr>' + ''.join([f"<tr><td>{c['question_id']}</td><td>{c['before']}</td><td>{c['after']}</td><td><span class='badge badge-{c['direction']}'>{c['direction'].upper()}</span></td></tr>" for c in question_diff.get('grade_changes', [])[:20]]) + '</table>' if question_diff.get('grade_changes') else '<p>No grade changes detected.</p>'}
        </div>

        <div class="section">
            <h2>Recommendations</h2>
            <div class="card">
                {'<p class="positive"><strong>✅ RECOMMENDATION: KEEP CHANGES</strong></p><p>The configuration changes resulted in improved quality score and/or reduced abstention rate.</p>' if delta_metrics['quality_score']['delta'] > 0 or delta_metrics['n_not_attempted']['delta'] < 0 else '<p class="negative"><strong>⚠️ RECOMMENDATION: REVIEW CHANGES</strong></p><p>The configuration changes did not improve quality score. Further investigation recommended.</p>'}
            </div>
        </div>

        <div class="footer">
            <p>Generated by CustomGPT A/B Comparison Tool</p>
            <p>BEFORE: {before_run_id} | AFTER: {after_run_id}</p>
        </div>
    </div>
</body>
</html>"""

    with open(output_path, 'w') as f:
        f.write(html)

    print(f"✅ HTML report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare BEFORE and AFTER CustomGPT benchmark runs"
    )
    parser.add_argument(
        "--before-run",
        type=str,
        required=True,
        help="BEFORE run ID or full path (e.g., 20260125_225341_787)"
    )
    parser.add_argument(
        "--after-run",
        type=str,
        required=True,
        help="AFTER run ID or full path (e.g., 20260127_XXXXXX_XXX)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for comparison report (default: results)"
    )

    args = parser.parse_args()

    # Resolve run directories
    before_dir = args.before_run if os.path.isdir(args.before_run) else f"results/run_{args.before_run}"
    after_dir = args.after_run if os.path.isdir(args.after_run) else f"results/run_{args.after_run}"

    print(f"📊 CustomGPT A/B Comparison")
    print(f"=" * 60)
    print(f"BEFORE: {before_dir}")
    print(f"AFTER:  {after_dir}")
    print(f"=" * 60)

    # Load benchmark results
    print("\n📂 Loading benchmark results...")
    before_results = load_benchmark_results(before_dir)
    after_results = load_benchmark_results(after_dir)

    # Extract CustomGPT metrics
    before_metrics = get_customgpt_metrics(before_results)
    after_metrics = get_customgpt_metrics(after_results)

    if not before_metrics:
        print("❌ Error: CustomGPT_RAG not found in BEFORE results")
        sys.exit(1)

    if not after_metrics:
        print("❌ Error: CustomGPT_RAG not found in AFTER results")
        sys.exit(1)

    print(f"   BEFORE: {before_metrics.get('n_correct', 0)} correct, "
          f"{before_metrics.get('n_incorrect', 0)} wrong, "
          f"{before_metrics.get('n_not_attempted', 0)} abstain")
    print(f"   AFTER:  {after_metrics.get('n_correct', 0)} correct, "
          f"{after_metrics.get('n_incorrect', 0)} wrong, "
          f"{after_metrics.get('n_not_attempted', 0)} abstain")

    # Load judge evaluations for question-level comparison
    print("\n📋 Loading judge evaluations...")
    before_evals = load_judge_evaluations(before_dir)
    after_evals = load_judge_evaluations(after_dir)
    print(f"   BEFORE: {len(before_evals)} evaluations")
    print(f"   AFTER:  {len(after_evals)} evaluations")

    # Compute deltas
    print("\n📈 Computing delta metrics...")
    delta_metrics = compute_delta_metrics(before_metrics, after_metrics)

    # Quality score change
    quality_delta = delta_metrics['quality_score']['delta']
    print(f"   Quality Score: {before_metrics.get('quality_score', 0):.3f} → "
          f"{after_metrics.get('quality_score', 0):.3f} "
          f"({'+' if quality_delta > 0 else ''}{quality_delta:.3f})")

    # Question-level analysis
    print("\n🔍 Analyzing question-level changes...")
    question_diff = compute_question_level_diff(before_evals, after_evals)
    print(f"   Improved:  {len(question_diff.get('improved', []))} questions")
    print(f"   Regressed: {len(question_diff.get('regressed', []))} questions")
    print(f"   Stable:    {len(question_diff.get('stable_correct', [])) + len(question_diff.get('stable_wrong', [])) + len(question_diff.get('stable_abstain', []))} questions")

    # Statistical tests
    print("\n📊 Running statistical tests...")
    stats_results = compute_statistical_significance(before_metrics, after_metrics)
    if "error" in stats_results:
        print(f"   ⚠️ {stats_results['error']}")
    else:
        chi2_result = stats_results.get('grade_distribution_chi2', {})
        print(f"   Chi-square test: p={chi2_result.get('p_value', 'N/A'):.4f}")
        print(f"   {chi2_result.get('interpretation', '')}")

    # Generate HTML report
    print("\n📝 Generating comparison report...")
    output_path = Path(args.output_dir) / f"customgpt_ab_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    generate_comparison_report_html(
        args.before_run,
        args.after_run,
        before_metrics,
        after_metrics,
        delta_metrics,
        question_diff,
        stats_results,
        str(output_path)
    )

    # Save JSON results
    json_output = {
        "before_run": args.before_run,
        "after_run": args.after_run,
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "delta_metrics": delta_metrics,
        "question_diff": {
            "improved_count": len(question_diff.get("improved", [])),
            "regressed_count": len(question_diff.get("regressed", [])),
            "stable_count": len(question_diff.get("stable_correct", [])) + len(question_diff.get("stable_wrong", [])) + len(question_diff.get("stable_abstain", [])),
            "improved": question_diff.get("improved", []),
            "regressed": question_diff.get("regressed", []),
            "grade_changes": question_diff.get("grade_changes", [])
        },
        "stats_results": stats_results,
        "timestamp": datetime.now().isoformat()
    }

    json_path = output_path.with_suffix('.json')
    with open(json_path, 'w') as f:
        json.dump(json_output, f, indent=2, cls=NumpyEncoder)
    print(f"✅ JSON results saved to: {json_path}")

    # Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    print(f"Quality Score: {before_metrics.get('quality_score', 0):.3f} → {after_metrics.get('quality_score', 0):.3f} "
          f"({'↑' if quality_delta > 0 else '↓' if quality_delta < 0 else '='} {abs(quality_delta):.3f})")
    print(f"Volume Score:  {before_metrics.get('volume_score', 0):.3f} → {after_metrics.get('volume_score', 0):.3f}")
    print(f"Abstentions:   {before_metrics.get('n_not_attempted', 0)} → {after_metrics.get('n_not_attempted', 0)}")
    print(f"Questions Improved:  {len(question_diff.get('improved', []))}")
    print(f"Questions Regressed: {len(question_diff.get('regressed', []))}")

    # Recommendation
    print("\n" + "=" * 60)
    if quality_delta > 0:
        print("✅ RECOMMENDATION: KEEP CHANGES - Quality score improved")
    elif quality_delta < 0:
        print("⚠️ RECOMMENDATION: REVIEW CHANGES - Quality score decreased")
    else:
        print("📋 RECOMMENDATION: NO CHANGE - Quality score unchanged")
    print("=" * 60)


if __name__ == "__main__":
    main()
