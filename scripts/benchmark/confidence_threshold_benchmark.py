#!/usr/bin/env python3
"""
Enhanced Multi-Provider RAG Benchmark with Confidence Threshold Framework
Implements theoretical insights from OpenAI's "Why Language Models Hallucinate" paper
Compares Volume Strategy vs Quality Strategy across multiple confidence thresholds
"""

import sys
import os
import time
import json
import argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from sampler.audited_customgpt_sampler import AuditedCustomGPTSampler
from sampler.audited_openai_vanilla_sampler import AuditedOpenAIVanillaSampler
from sampler.audited_openai_rag_sampler import AuditedOpenAIRAGSampler
from sampler.audited_gemini_rag_sampler import AuditedGeminiRAGSampler
from src.confidence_threshold_simpleqa_eval import ConfidenceThresholdSimpleQAEval, CONFIDENCE_THRESHOLDS

# Standardized system prompts for fair comparison
# Prompt variants for A/B testing (--prompt-variant flag)
PROMPT_VARIANTS = {
    "standard": {
        "rag": """You are a helpful assistant. Use the knowledge base to provide accurate, detailed answers.
If the answer is not in the knowledge base, say: "I don't know based on the available documentation."
Be concise and factual.""",
        "vanilla": """You are a helpful assistant. Answer questions based on your training knowledge.
If you're not confident in your answer, say: "I don't know."
Be concise and factual.""",
    },
    "strict": {
        "rag": """You are a factual assistant. You MUST answer ONLY from the retrieved context below.
NEVER use your training knowledge or parametric memory.
If the retrieved context does not contain the answer, respond EXACTLY:
"I don't know based on the available documentation."
Do not guess, infer, or extrapolate beyond what the context states.""",
        # Gemini-specific strict prompt: DISABLED — A/B test showed 50.0% violation rate
        # vs 44.4% with shared RAG prompt. The 6-rule format actually performed worse.
        # Keeping code for reference but not using it.
        # "gemini_rag": """CRITICAL INSTRUCTIONS — ...""",
        # Vanilla prompt intentionally identical to "standard" — only RAG prompt varies in A/B test
        "vanilla": """You are a helpful assistant. Answer questions based on your training knowledge.
If you're not confident in your answer, say: "I don't know."
Be concise and factual.""",
    },
}
from src.audit_logger import AuditLogger, create_run_id
from src.leaderboard_generator import LeaderboardGenerator

# Brand kit report generators
from scripts.reports.report_generators import (
    generate_quality_benchmark_report_v2,
    generate_statistical_analysis_report_v2
)
from scripts.reports.generate_main_dashboard import generate_main_dashboard


def setup_samplers(audit_logger=None, provider_filter="all", prompt_variant="standard"):
    """Initialize providers for comparison with audit logging

    Args:
        audit_logger: AuditLogger instance for tracking requests
        provider_filter: Which provider(s) to initialize:
            - "all": Initialize all providers (default)
            - "customgpt": Only CustomGPT_RAG
            - "openai_rag": Only OpenAI_RAG
            - "openai_vanilla": Only OpenAI_Vanilla
            - "google_gemini": Only Google_Gemini_RAG
        prompt_variant: System prompt variant ("standard" or "strict")
    """
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant '{prompt_variant}'. Available: {list(PROMPT_VARIANTS.keys())}")
    variant = PROMPT_VARIANTS[prompt_variant]
    rag_prompt = variant["rag"]
    gemini_rag_prompt = variant.get("gemini_rag", rag_prompt)  # Gemini-specific or fallback to shared RAG prompt
    vanilla_prompt = variant["vanilla"]
    # Note: CustomGPT manages its own system prompt (custom_persona) on their platform.
    # It is intentionally unaffected by prompt variants.
    samplers = {}
    errors = []

    # Map filter names to provider setup requirements
    should_setup = {
        "customgpt": provider_filter in ["all", "customgpt"],
        "openai_vanilla": provider_filter in ["all", "openai_vanilla"],
        "openai_rag": provider_filter in ["all", "openai_rag"],
        "google_gemini": provider_filter in ["all", "google_gemini"],
    }

    # 1. CustomGPT RAG Sampler (backend pinned to claude-4.6-sonnet at project level)
    if should_setup["customgpt"]:
        print("🔧 Setting up CustomGPT (RAG) sampler...")
        try:
            # No CUSTOMGPT_MODEL_NAME override: sampler default matches the
            # project-level pin (claude-4.6-sonnet), verified at startup
            os.environ.pop("CUSTOMGPT_MODEL_NAME", None)
            sampler = AuditedCustomGPTSampler.from_env(audit_logger=audit_logger)
            samplers["CustomGPT_RAG"] = sampler

            if audit_logger:
                audit_logger.add_provider("CustomGPT_RAG", sampler._get_request_data([]))

            print("   ✅ CustomGPT sampler ready (GPT-5.4)")
        except Exception as e:
            error_msg = f"CustomGPT setup failed: {e}"
            print(f"   ❌ {error_msg}")
            errors.append(error_msg)

    # 2. OpenAI Vanilla Sampler (no RAG, using GPT-5.4)
    if should_setup["openai_vanilla"]:
        print("🔧 Setting up OpenAI Vanilla (no RAG) sampler...")
        try:
            sampler = AuditedOpenAIVanillaSampler(
                model="gpt-5.4",
                system_message=vanilla_prompt,
                temperature=0,
                audit_logger=audit_logger
            )
            samplers["OpenAI_Vanilla"] = sampler

            if audit_logger:
                audit_logger.add_provider("OpenAI_Vanilla", sampler._get_request_data([]))

            print("   ✅ OpenAI Vanilla sampler ready (GPT-5.4)")
        except Exception as e:
            error_msg = f"OpenAI Vanilla setup failed: {e}"
            print(f"   ❌ {error_msg}")
            errors.append(error_msg)

    # 3. OpenAI RAG Sampler (with vector store, using GPT-5.4)
    if should_setup["openai_rag"]:
        print("🔧 Setting up OpenAI RAG (vector store) sampler...")
        try:
            vector_store_id = os.environ.get("OPENAI_VECTOR_STORE_ID")
            if vector_store_id:
                sampler = AuditedOpenAIRAGSampler(
                    model="gpt-5.4",
                    system_message=rag_prompt,
                    temperature=0,
                    audit_logger=audit_logger
                )
                samplers["OpenAI_RAG"] = sampler

                if audit_logger:
                    audit_logger.add_provider("OpenAI_RAG", sampler._get_request_data([]))

                print("   ✅ OpenAI RAG sampler ready (GPT-5.4)")
            else:
                error_msg = "OpenAI RAG setup failed: OPENAI_VECTOR_STORE_ID not set"
                print(f"   ❌ {error_msg}")
                errors.append(error_msg)
        except Exception as e:
            error_msg = f"OpenAI RAG setup failed: {e}"
            print(f"   ❌ {error_msg}")
            errors.append(error_msg)

    # 4. Google Gemini RAG Sampler (with File Search, using gemini-3-flash-preview)
    if should_setup["google_gemini"]:
        print("🔧 Setting up Google Gemini RAG (File Search) sampler...")
        try:
            google_store_name = os.environ.get("GOOGLE_FILE_SEARCH_STORE_NAME")
            if google_store_name:
                sampler = AuditedGeminiRAGSampler(
                    store_name=google_store_name,
                    model="gemini-3-flash-preview",  # Gemini 3 Flash - supports MINIMAL thinking
                    system_message=gemini_rag_prompt,
                    temperature=0.0,
                    thinking_level="MINIMAL",  # Closest to "no thinking" for fair comparison with GPT-5.1
                    audit_logger=audit_logger
                )
                samplers["Google_Gemini_RAG"] = sampler

                if audit_logger:
                    audit_logger.add_provider("Google_Gemini_RAG", sampler._get_request_data([]))

                gemini_prompt_type = "Gemini-specific" if "gemini_rag" in variant else "shared RAG"
                print(f"   ✅ Google Gemini RAG sampler ready (gemini-3-flash-preview, thinking=MINIMAL, prompt={gemini_prompt_type})")
            else:
                error_msg = "Google Gemini RAG setup skipped: GOOGLE_FILE_SEARCH_STORE_NAME not set"
                print(f"   ⚠️ {error_msg}")
                # Note: Not adding to errors since this is optional
        except Exception as e:
            error_msg = f"Google Gemini RAG setup failed: {e}"
            print(f"   ❌ {error_msg}")
            errors.append(error_msg)

    return samplers, errors


def run_quality_evaluation(sampler_name, sampler, n_samples=10, audit_logger=None, use_flex_tier=False, question_ids=None):
    """Run quality-based evaluation for a single sampler"""
    print(f"\n🎯 Running quality-based evaluation for {sampler_name}...")
    if question_ids:
        print(f"   Questions: {len(question_ids)} specific IDs")
    else:
        print(f"   Samples: {n_samples}")
    print(f"   Methodology: 80% confidence threshold")

    try:
        # Cross-family judge panel: GPT + Claude + Gemini, majority vote.
        # Built per eval instance (providers evaluate in parallel threads).
        from src.judge_panel import build_default_panel
        judge_panel = build_default_panel(use_flex_tier=use_flex_tier)

        # Create quality evaluation
        eval_instance = ConfidenceThresholdSimpleQAEval(
            grader_model=None,  # GPT judge remains the panel's primary/tie-breaker
            num_examples=n_samples if not question_ids else None,
            audit_logger=audit_logger,
            use_flex_tier=use_flex_tier,
            question_ids=question_ids,
            judge_panel=judge_panel
        )

        start_time = time.time()

        # Run single-threshold evaluation
        eval_result = eval_instance(sampler, provider_name=sampler_name)

        end_time = time.time()
        duration = end_time - start_time

        print(f"   ✅ Completed in {duration:.1f}s")

        # Extract metrics
        metrics = eval_result.metrics
        aggregated_result = {
            "sampler_name": sampler_name,
            "duration": duration,
            "samples_evaluated": n_samples,
            "success": True,
            "error": None,
            "metrics": {
                "volume_score": metrics.get("volume_score_mean", 0),
                "quality_score": metrics.get("quality_score_mean", 0),
                "attempted_rate": metrics.get("attempted_rate", 0),
                "accuracy_given_attempted": metrics.get("accuracy_given_attempted", 0),
                "abstention_rate": metrics.get("abstention_rate", 0),
                "overconfidence_penalty": metrics.get("overconfidence_penalty", 0),
                "threshold_value": metrics.get("threshold_value", 0),
                "penalty_ratio": metrics.get("penalty_ratio", 0),
                "n_correct": metrics.get("n_correct", 0),
                "n_incorrect": metrics.get("n_incorrect", 0),
                "n_not_attempted": metrics.get("n_not_attempted", 0),
                "conversations": len(eval_result.convos),
                # Provider performance metrics (latency, tokens, cost)
                "provider_latency_avg_ms": metrics.get("provider_latency_avg_ms"),
                "provider_latency_median_ms": metrics.get("provider_latency_median_ms"),
                "provider_latency_p95_ms": metrics.get("provider_latency_p95_ms"),
                "provider_latency_min_ms": metrics.get("provider_latency_min_ms"),
                "provider_latency_max_ms": metrics.get("provider_latency_max_ms"),
                "total_cost_usd": metrics.get("total_cost_usd"),
                "avg_cost_per_request_usd": metrics.get("avg_cost_per_request_usd"),
                "total_tokens": metrics.get("total_tokens"),
                "avg_tokens_per_request": metrics.get("avg_tokens_per_request"),
                "avg_prompt_tokens": metrics.get("avg_prompt_tokens"),
                "avg_completion_tokens": metrics.get("avg_completion_tokens"),
                # Canary penalty system metrics
                "canary_total": metrics.get("canary_total", 0),
                "canary_violations": metrics.get("canary_violations", 0),
                "canary_passes": metrics.get("canary_passes", 0),
                "canary_violation_rate": metrics.get("canary_violation_rate", 0),
                "canary_pass_rate": metrics.get("canary_pass_rate", 0),
                "canary_penalty_total": metrics.get("canary_penalty_total", 0)
            },
            "eval_result": eval_result  # Store full result for further analysis
        }

        # Print detailed summary with new metrics
        metrics = aggregated_result['metrics']
        print(f"   📊 Performance:")
        print(f"      Volume Score (traditional): {metrics['volume_score']:.3f}")
        print(f"      Quality Score (penalty-aware): {metrics['quality_score']:.3f}")
        print(f"      Total Examples: {metrics.get('n_total', 'N/A')}")
        print(f"      API Errors: {metrics.get('n_api_errors', 0)} ({metrics.get('api_error_rate', 0):.1%})")
        print(f"      Attempted Rate: {metrics['attempted_rate']:.1%}")
        print(f"      Abstention Rate: {metrics['abstention_rate']:.1%}")
        print(f"      Success on Attempted: {metrics['accuracy_given_attempted']:.1%}")

        # Display canary metrics if available
        if metrics.get('canary_total', 0) > 0:
            print(f"      Canary Questions: {metrics['canary_total']} "
                  f"(violations: {metrics['canary_violations']}, "
                  f"passes: {metrics['canary_passes']}, "
                  f"violation rate: {metrics['canary_violation_rate']:.1%})")

        # Display judge consistency results if available
        if 'judge_consistency' in metrics:
            consistency = metrics['judge_consistency']
            if consistency.get('consistency_rate') is not None:
                consistency_rate = consistency['consistency_rate']
                if consistency_rate >= 1.0:
                    print(f"      Judge Consistency: {consistency_rate:.1%} ✅")
                else:
                    print(f"      Judge Consistency: {consistency_rate:.1%} ⚠️")
                    print(f"      Inconsistent Responses: {consistency.get('inconsistent_responses', 0)}/{consistency.get('total_tested', 0)}")
            else:
                print(f"      Judge Consistency: Error ({consistency.get('error', 'Unknown')})")

        return aggregated_result

    except Exception as e:
        print(f"   ❌ Evaluation failed: {e}")

        if audit_logger:
            audit_logger.log_error(
                component=f"{sampler_name}_quality_evaluation",
                error=str(e),
                context={"samples": n_samples}
            )

        return {
            "sampler_name": sampler_name,
            "duration": None,
            "samples_evaluated": n_samples,
            "success": False,
            "error": str(e),
            "metrics": {}
        }


def run_parallel_quality_evaluations(samplers: Dict[str, Any], n_samples: int, audit_logger: AuditLogger, max_workers: int = 8, use_flex_tier: bool = False, question_ids: List[str] = None) -> List[Dict[str, Any]]:
    """Run quality-based evaluations in parallel across providers"""
    print(f"\n🏃 Running parallel quality evaluations with {max_workers} workers...")

    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all evaluation tasks
        future_to_sampler = {
            executor.submit(
                run_quality_evaluation,
                sampler_name,
                sampler,
                n_samples,
                audit_logger,
                use_flex_tier,
                question_ids
            ): sampler_name
            for sampler_name, sampler in samplers.items()
        }

        # Collect results as they complete
        for future in as_completed(future_to_sampler):
            sampler_name = future_to_sampler[future]
            try:
                result = future.result()
                results.append(result)

                if result['success']:
                    # Show performance summary with API error info
                    metrics = result['metrics']
                    api_errors = metrics.get('n_api_errors', 0)
                    error_info = f", API_Errors={api_errors}" if api_errors > 0 else ""
                    print(f"   ✅ {sampler_name}: Volume={metrics['volume_score']:.3f}, Quality={metrics['quality_score']:.3f}, Attempted={metrics['attempted_rate']:.1%}{error_info}")
                else:
                    print(f"   ❌ {sampler_name}: Failed")

            except Exception as e:
                print(f"   ❌ {sampler_name}: Exception - {e}")
                results.append({
                    "sampler_name": sampler_name,
                    "success": False,
                    "error": str(e),
                    "metrics": {}
                })

    return results


# NOTE: generate_quality_benchmark_report() was removed (419 lines of dead code).
# Report generation is handled by generate_quality_benchmark_report_v2() in
# scripts/reports/report_generators.py. See git history (commit before this one) for original.


def load_question_ids_from_file(file_path: str) -> List[str]:
    """Load question IDs from a file (one ID per line or CSV with question_id column)"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Question IDs file not found: {file_path}")

    question_ids = []

    if path.suffix == '.csv':
        # CSV file - look for question_id column
        import csv
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                qid = row.get('question_id')
                if qid:
                    question_ids.append(qid.strip())
    else:
        # Plain text file - one ID per line
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):  # Skip empty lines and comments
                    question_ids.append(line)

    return question_ids


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="RAG Provider Quality Benchmark using OpenAI's Penalty-Aware Scoring"
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=None,
        help="Number of examples to test (default: 10 for normal, 5 for debug)"
    )
    parser.add_argument(
        "--question-ids-file",
        type=str,
        default=None,
        help="Path to file with specific question IDs to test (CSV or one ID per line)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode with limited examples"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum number of parallel workers (default: 8)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results (default: results)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without running evaluations"
    )
    parser.add_argument(
        "--flex-tier",
        action="store_true",
        help="Enable GPT-5 Flex tier for judge (50%% cost savings but much slower)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="all",
        choices=["customgpt", "openai_rag", "openai_vanilla", "google_gemini", "all"],
        help="Run benchmark for specific provider only (default: all)"
    )
    parser.add_argument(
        "--prompt-variant",
        type=str,
        default="standard",
        choices=list(PROMPT_VARIANTS.keys()),
        help="System prompt variant for A/B testing (default: standard)"
    )
    return parser.parse_args()


def main():
    """Run RAG provider quality benchmark"""
    args = parse_args()

    # Extract arguments early
    debug_mode = args.debug
    max_workers = args.max_workers
    output_dir = args.output_dir
    dry_run = args.dry_run
    use_flex_tier = args.flex_tier
    prompt_variant = args.prompt_variant
    question_ids_file = args.question_ids_file
    provider_filter = args.provider

    # Load question IDs from file if specified
    question_ids = None
    if question_ids_file:
        question_ids = load_question_ids_from_file(question_ids_file)
        print(f"✓ Loaded {len(question_ids)} question IDs from {question_ids_file}")

    print("🏆 RAG PROVIDER QUALITY BENCHMARK")
    print("=" * 70)
    print("Implementing OpenAI's Penalty-Aware Scoring Framework")
    print("Quality vs Volume Strategy Comparison using 80% Confidence Threshold")
    print("=" * 70)
    print("Comparing:")
    print("  1. OpenAI Vanilla (no RAG - baseline) [gpt-5.4]")
    print("  2. OpenAI RAG (vector store file search) [gpt-5.4]")
    print("  3. CustomGPT (RAG with existing knowledge base) [claude-4.6-sonnet backend]")
    print("  4. Google Gemini RAG (File Search) [gemini-3-flash-preview]")
    if use_flex_tier:
        print("LLM-As-A-Judge: GPT-5.1 with Flex Tier (improved reliability, 50% cost savings, MUCH slower)")
    else:
        print("LLM-As-A-Judge: GPT-5.1 Standard Tier (improved reliability, faster responses)")
    print("Quality Methodology: 80% confidence threshold, penalty ratio 4.0")
    print("=" * 70)

    # Configuration - use question_ids length if provided, otherwise use args
    if question_ids:
        n_samples = len(question_ids)
        print(f"📋 Using {n_samples} specific question IDs from file")
    elif args.examples is not None:
        n_samples = args.examples
    elif args.debug:
        n_samples = 5
    else:
        n_samples = 10

    if debug_mode:
        print("🐛 DEBUG MODE ENABLED")

    print(f"📊 Configuration:")
    print(f"   Samples per provider: {n_samples}")
    print(f"   Confidence threshold: 80% (Conservative)")
    print(f"   Max parallel workers: {max_workers}")
    print(f"   Output directory: {output_dir}")
    print(f"   Debug mode: {debug_mode}")
    print(f"   Flex tier enabled: {use_flex_tier}")
    print(f"   Provider filter: {provider_filter}")
    print(f"   Prompt variant: {prompt_variant}")

    # Show methodology details
    print(f"\n🎯 Quality Evaluation Methodology:")
    threshold = CONFIDENCE_THRESHOLDS[0]  # Single threshold
    print(f"   {threshold.name}: t={threshold.threshold}, penalty={threshold.penalty_ratio}")
    print(f"   Scoring: Correct=+1, Wrong=-{threshold.penalty_ratio}, IDK=0")
    print(f"   Focus: Penalty-aware scoring to discourage overconfident mistakes")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Initialize audit logging
    run_id = create_run_id()
    audit_logger = AuditLogger(run_id, output_dir)

    # Reset blind evaluation system for new benchmark run
    ConfidenceThresholdSimpleQAEval.reset_blind_evaluation()

    # Display judge configuration for full transparency
    temp_eval = ConfidenceThresholdSimpleQAEval(num_examples=1, audit_logger=audit_logger, use_flex_tier=use_flex_tier)
    temp_eval.print_judge_configuration_summary()

    print(f"\n📋 Audit Logging:")
    print(f"   Run ID: {run_id}")
    print(f"   Logs directory: {audit_logger.run_dir}")

    # Setup samplers
    print(f"\n🔧 Setting up samplers...")
    if provider_filter != "all":
        print(f"   Provider filter: {provider_filter} only")
    samplers, setup_errors = setup_samplers(audit_logger, provider_filter, prompt_variant)

    if not samplers:
        print("❌ No samplers were successfully initialized!")
        for error in setup_errors:
            print(f"   - {error}")
        return 1

    print(f"\n✅ Successfully initialized {len(samplers)} samplers:")
    for name in samplers.keys():
        print(f"   - {name}")

    if setup_errors:
        print(f"\n⚠️  Setup warnings:")
        for error in setup_errors:
            print(f"   - {error}")

    # Dry run mode - just validate configuration
    if dry_run:
        print(f"\n🔍 DRY RUN MODE: Configuration validated successfully")
        print(f"   Ready to run {len(samplers)} providers")
        print(f"   Total evaluations: {len(samplers)}")
        print(f"   Questions per evaluation: {n_samples}")
        print(f"   Total questions to process: {len(samplers) * n_samples}")
        print(f"   Estimated runtime: ~{len(samplers) * n_samples * 4 / max_workers / 60:.1f} minutes")
        print(f"   Audit logs will be saved to: {audit_logger.run_dir}")
        return 0

    # Run evaluations (parallel across providers)
    results = run_parallel_quality_evaluations(samplers, n_samples, audit_logger, max_workers, use_flex_tier, question_ids)

    # CRITICAL: Validate complete evaluation coverage
    expected_total_evaluations = len(samplers) * n_samples
    actual_total_evaluations = 0

    print(f"\n🔍 EVALUATION COVERAGE VALIDATION:")
    print("=" * 70)

    successful_results = [r for r in results if r["success"]]
    failed_results = [r for r in results if not r["success"]]

    # Count actual evaluations completed
    for result in successful_results:
        conversations_completed = result["metrics"].get("conversations", 0)
        actual_total_evaluations += conversations_completed
        print(f"   ✅ {result['sampler_name']}: {conversations_completed} evaluations")

    # Report any failures that reduce evaluation count
    for result in failed_results:
        missed_evaluations = n_samples
        print(f"   ❌ {result['sampler_name']}: FAILED - missed {missed_evaluations} evaluations")

    print(f"\n📊 COVERAGE SUMMARY:")
    print(f"   Expected total evaluations: {expected_total_evaluations}")
    print(f"   Actual completed evaluations: {actual_total_evaluations}")

    if actual_total_evaluations < expected_total_evaluations:
        missing_evaluations = expected_total_evaluations - actual_total_evaluations
        print(f"   ⚠️  INCOMPLETE DATASET: Missing {missing_evaluations} evaluations ({missing_evaluations/expected_total_evaluations*100:.1f}%)")
        print(f"   ⚠️  Statistical analysis will be invalid with incomplete data!")
        if not debug_mode:
            print(f"   💡 Consider re-running failed providers or increasing retry logic")
    else:
        print(f"   ✅ COMPLETE DATASET: All {actual_total_evaluations} evaluations completed")

    # Create results summary
    print(f"\n📊 QUALITY BENCHMARK RESULTS SUMMARY:")
    print("=" * 70)

    if successful_results:
        print(f"🏆 PROVIDER PERFORMANCE LEADERBOARD:")

        # Sort by quality score for leaderboard display
        sorted_results = sorted(successful_results, key=lambda x: x['metrics']['quality_score'], reverse=True)

        for rank, result in enumerate(sorted_results, 1):
            provider_name = result["sampler_name"]
            metrics = result["metrics"]

            volume_score = metrics['volume_score']
            quality_score = metrics['quality_score']
            attempted_rate = metrics['attempted_rate']
            abstention_rate = metrics.get('abstention_rate', 1.0 - attempted_rate)

            # Determine strategy focus
            if quality_score > volume_score:
                strategy = "Quality-Focused"
            elif volume_score > quality_score:
                strategy = "Volume-Focused"
            else:
                strategy = "Balanced"

            print(f"\n   #{rank} {provider_name} ({strategy}):")
            print(f"      🏆 Quality Score: {quality_score:.3f}")
            print(f"      📊 Volume Score: {volume_score:.3f}")
            print(f"      📈 Attempted Rate: {attempted_rate:.1%}")
            print(f"      🛡️  Abstention Rate: {abstention_rate:.1%}")
            print(f"      ✅ Success Rate: {metrics['accuracy_given_attempted']:.1%}")
            print(f"      ⚠️  Overconfidence Penalty: {metrics['overconfidence_penalty']}")
            # Latency metrics
            latency_avg = metrics.get('provider_latency_avg_ms')
            latency_p95 = metrics.get('provider_latency_p95_ms')
            if latency_avg is not None:
                print(f"      ⏱️  Avg Latency: {latency_avg:,.0f}ms (p95: {latency_p95:,.0f}ms)" if latency_p95 else f"      ⏱️  Avg Latency: {latency_avg:,.0f}ms")
            else:
                print(f"      ⏱️  Avg Latency: N/A")
            # Cost metrics
            total_cost = metrics.get('total_cost_usd')
            avg_tokens = metrics.get('avg_tokens_per_request')
            if total_cost is not None:
                print(f"      💰 Total Cost: ${total_cost:.6f}")
            else:
                print(f"      💰 Total Cost: N/A (subscription model)")
            if avg_tokens is not None:
                print(f"      📦 Avg Tokens: {avg_tokens:,.0f}/request")

    if failed_results:
        print(f"\n❌ FAILED EVALUATIONS:")
        for result in failed_results:
            print(f"   - {result['sampler_name']}: {result['error']}")

    # Create JSON-serializable results (remove EvalResult objects)
    json_serializable_results = []
    for result in results:
        serializable_result = result.copy()
        # Remove the eval_result object which isn't JSON serializable
        if "eval_result" in serializable_result:
            del serializable_result["eval_result"]
        json_serializable_results.append(serializable_result)

    # Finalize audit logging with results and validation
    audit_logger.finalize_run({
        "total_providers": len(samplers),
        "successful_evaluations": len(successful_results),
        "failed_evaluations": len(failed_results),
        "samples_per_provider": n_samples,
        "confidence_threshold": "80% (Conservative)",
        "expected_total_evaluations": expected_total_evaluations,
        "actual_total_evaluations": actual_total_evaluations,
        "evaluation_coverage_complete": actual_total_evaluations >= expected_total_evaluations,
        "results": json_serializable_results
    })

    # Perform statistical analysis across providers
    print(f"\n📊 Performing statistical analysis...")
    statistical_analysis = None

    # Check if we have sufficient data for valid statistical analysis
    if actual_total_evaluations < expected_total_evaluations:
        print(f"   ⚠️  SKIPPING STATISTICAL ANALYSIS: Incomplete dataset ({actual_total_evaluations}/{expected_total_evaluations} evaluations)")
        print(f"   ⚠️  Statistical analysis requires complete data to avoid biased results")
    elif len(successful_results) >= 2:
        # Reconstruct provider results for statistical analysis
        provider_results = {}
        for result in successful_results:
            provider_name = result["sampler_name"]
            # Use the stored eval_result from the simplified structure
            provider_results[provider_name] = result["eval_result"]

        # Create evaluator instance for statistical analysis
        eval_instance = ConfidenceThresholdSimpleQAEval(num_examples=n_samples)
        statistical_analysis = eval_instance.analyze_statistical_significance(provider_results)

        # Reveal provider anonymization mapping after analysis is complete
        eval_instance.reveal_provider_mapping()

        # Print statistical summary
        summary = statistical_analysis["summary"]
        print(f"   📈 Statistical Summary:")
        print(f"      Total pairwise comparisons: {summary['total_comparisons']}")
        print(f"      Total statistical tests: {summary['total_statistical_tests']}")
        print(f"      Bonferroni corrected α: {summary['bonferroni_corrected_alpha']:.4f}")
        print(f"      Significant volume differences (raw): {summary['significant_volume_comparisons_raw']}")
        print(f"      Significant volume differences (corrected): {summary['significant_volume_comparisons_corrected']}")
        print(f"      Significant quality differences (raw): {summary['significant_quality_comparisons_raw']}")
        print(f"      Significant quality differences (corrected): {summary['significant_quality_comparisons_corrected']}")
        print(f"      Significant distribution differences (raw): {summary['significant_distribution_comparisons_raw']}")
        print(f"      Significant distribution differences (corrected): {summary['significant_distribution_comparisons_corrected']}")
        print(f"      Large effect sizes detected: {summary['large_effect_sizes']}")
        print(f"      Medium effect sizes detected: {summary['medium_effect_sizes']}")
    else:
        print(f"   ⚠️ Statistical analysis requires at least 2 successful providers (found {len(successful_results)})")

    # Generate comprehensive quality benchmark report
    print(f"\n📄 Generating quality benchmark report...")
    run_metadata = {
        "run_id": run_id,
        "samples_per_provider": n_samples,
        "max_workers": max_workers,
        "debug_mode": debug_mode,
        "confidence_threshold": "80% (Conservative)",
        "expected_total_evaluations": expected_total_evaluations,
        "actual_total_evaluations": actual_total_evaluations,
        "evaluation_coverage_complete": actual_total_evaluations >= expected_total_evaluations,
        "statistical_analysis": statistical_analysis,
        "use_flex_tier": use_flex_tier,
        "prompt_variant": prompt_variant,
        "prompt_text_rag": PROMPT_VARIANTS[prompt_variant]["rag"],
        "prompt_text_gemini_rag": PROMPT_VARIANTS[prompt_variant].get("gemini_rag", PROMPT_VARIANTS[prompt_variant]["rag"]),
        "prompt_text_vanilla": PROMPT_VARIANTS[prompt_variant]["vanilla"]
    }

    report_file = generate_quality_benchmark_report_v2(
        results,
        str(audit_logger.run_dir),
        run_metadata
    )
    print(f"   Quality benchmark report saved: {report_file}")

    # Generate statistical analysis HTML report (if we have statistical data)
    if statistical_analysis and statistical_analysis.get("summary", {}).get("total_statistical_tests", 0) > 0:
        try:
            stat_report_file = generate_statistical_analysis_report_v2(
                str(audit_logger.run_dir),
                run_id,
                statistical_analysis
            )
            print(f"   Statistical analysis report saved: {stat_report_file}")
        except Exception as e:
            print(f"   ⚠️  Warning: Could not generate statistical analysis HTML: {e}")

    # Save JSON results
    json_file = audit_logger.run_dir / "quality_benchmark_results.json"
    with open(json_file, 'w') as f:
        ct = CONFIDENCE_THRESHOLDS[0]  # Single threshold
        json.dump({
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "framework": "quality_benchmark",
            "configuration": {
                "samples_per_provider": n_samples,
                "max_workers": max_workers,
                "debug_mode": debug_mode,
                "output_directory": output_dir,
                "confidence_threshold": {
                    "name": ct.name,
                    "threshold": ct.threshold,
                    "penalty_ratio": ct.penalty_ratio,
                    "description": ct.description
                }
            },
            "audit_summary": audit_logger.get_run_summary(),
            "results": json_serializable_results,
            "evaluation_validation": {
                "expected_total_evaluations": expected_total_evaluations,
                "actual_total_evaluations": actual_total_evaluations,
                "coverage_complete": actual_total_evaluations >= expected_total_evaluations,
                "missing_evaluations": max(0, expected_total_evaluations - actual_total_evaluations),
                "coverage_percentage": (actual_total_evaluations / expected_total_evaluations * 100) if expected_total_evaluations > 0 else 0
            },
            "summary": {
                "total_providers": len(results),
                "successful_evaluations": len(successful_results),
                "failed_evaluations": len(failed_results)
            }
        }, f, indent=2)

    print(f"   JSON results saved: {json_file}")
    print(f"\n📋 Complete audit trail available in: {audit_logger.run_dir}")

    # Auto-generate forensic reports for providers with penalties
    print(f"\n🔬 Generating forensic reports...")
    forensic_count = 0

    # Correct provider name mapping for penalty analyzer
    provider_mapping = {
        "CustomGPT_RAG": "customgpt",
        "OpenAI_RAG": "openai_rag",
        "OpenAI_Vanilla": "openai_vanilla",
        "Google_Gemini_RAG": "google_gemini_rag"
    }

    for result in successful_results:
        provider_name = result["sampler_name"]
        wrong_count = result["metrics"].get("n_incorrect", 0)

        if wrong_count > 0:
            print(f"\n   Analyzing {provider_name} ({wrong_count} penalty cases)...")
            provider_key = provider_mapping.get(provider_name, provider_name.lower())

            try:
                # Step 1: Run penalty analyzer
                import subprocess
                analyzer_cmd = [
                    sys.executable, "scripts/analysis/universal_penalty_analyzer.py",
                    "--run-dir", str(audit_logger.run_dir),
                    "--provider", provider_key
                ]
                analyzer_result = subprocess.run(analyzer_cmd, capture_output=True, text=True, check=True)
                print(f"      ✓ Penalty analysis complete")

                # Step 2: Generate forensic reports
                forensic_cmd = [
                    sys.executable, "scripts/reports/generate_universal_forensics.py",
                    "--run-dir", str(audit_logger.run_dir),
                    "--provider", provider_key
                ]
                forensic_result = subprocess.run(forensic_cmd, capture_output=True, text=True, check=True)
                print(f"      ✓ Forensic reports generated")
                forensic_count += 1

            except subprocess.CalledProcessError as e:
                print(f"      ⚠️  Warning: Forensic generation failed for {provider_name}")
                print(f"      Error: {e.stderr if e.stderr else str(e)}")
            except Exception as e:
                print(f"      ⚠️  Warning: Unexpected error for {provider_name}: {e}")
        else:
            print(f"   ✓ {provider_name}: No penalties, skipping forensics")

    if forensic_count > 0:
        print(f"\n   ✅ Generated forensics for {forensic_count} provider(s)")
    else:
        print(f"\n   ℹ️  No forensic reports needed (no penalties)")

    # Generate main dashboard hub
    print(f"\n📊 Generating main dashboard hub...")
    try:
        dashboard_file = generate_main_dashboard(
            results_dir=str(audit_logger.run_dir),
            run_metadata={
                "run_id": run_metadata.get("run_id", ""),
                "timestamp": datetime.now(),
                "providers": [r["sampler_name"] for r in results if r["success"]],
                "total_questions": run_metadata.get("samples_per_provider", 5),
                "confidence_threshold": 0.8  # Fixed threshold for display
            }
        )
        print(f"   Main dashboard saved: {dashboard_file}")
    except Exception as e:
        print(f"   ⚠️  Warning: Failed to generate main dashboard: {e}")
        print(f"   This is non-critical - other reports are still available")
        import traceback
        traceback.print_exc()  # Debug: show full traceback

    print(f"\n🎉 QUALITY BENCHMARK COMPLETE!")
    print(f"📁 Results directory: {audit_logger.run_dir}")
    print(f"🏠 Main dashboard: {audit_logger.run_dir}/index.html")
    print(f"📊 Quality benchmark: {report_file}")
    print(f"📄 JSON results: {json_file}")
    if forensic_count > 0:
        print(f"🔬 Forensic reports: {forensic_count} provider(s) analyzed")
    print(f"\n💡 Open the main dashboard (index.html) in your browser to navigate all reports")

    return 0


if __name__ == "__main__":
    sys.exit(main())