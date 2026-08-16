"""
Estimate the API cost of the one-shot definitive campaign.

Provider per-query costs are measured from archived runs in results/run_*
(provider_requests.jsonl, estimated_cost_usd). Judge-panel costs are computed
from measured prompt/response sizes in judge_evaluations.jsonl and current
per-token pricing for the three panel judges.

Usage:
    python scripts/analysis/estimate_campaign_cost.py \
        [--questions 1000] [--repeats 3] [--gauntlet-questions 150] [--gauntlet-iterations 3]
"""

import argparse
import glob
import json
from collections import defaultdict

PROVIDERS = ["CustomGPT_RAG", "OpenAI_RAG", "Google_Gemini_RAG", "OpenAI_Vanilla"]

# Judge panel pricing ($ per 1M tokens) — see src/pricing_config.py
JUDGE_PRICING = {
    "gpt-5.4 (judge)": {"input": 2.50, "output": 15.00},
    "claude-sonnet-5 (judge)": {"input": 3.00, "output": 15.00},  # list; intro $2/$10 to 2026-08-31
    "gemini-3-flash-preview (judge)": {"input": 0.50, "output": 3.00},
}
# Conservative buffer over measured sizes (retries, longer answers, reasoning tokens)
JUDGE_TOKEN_BUFFER = 2.0

# Archived runs used gpt-5.1 ($1.25/$10); the campaign pins gpt-5.4 ($2.50/$15).
# Blended ~1.7x scaling on measured OpenAI per-query costs until gauntlet
# produces gpt-5.4 measurements (then this can drop back to 1.0).
PROVIDER_COST_SCALE = {"OpenAI_RAG": 1.7, "OpenAI_Vanilla": 1.7}


def measure_provider_costs():
    """Average per-query cost per provider across all archived runs."""
    costs = defaultdict(list)
    for path in glob.glob("results/run_*/provider_requests.jsonl"):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prov = r.get("provider") or r.get("metadata", {}).get("provider_type")
                c = r.get("estimated_cost_usd") or r.get("metadata", {}).get("estimated_cost_usd")
                if prov and c is not None:
                    costs[prov].append(float(c))
    return {p: (sum(v) / len(v), len(v)) for p, v in costs.items() if v}


def measure_judge_tokens():
    """Average judge prompt/response token sizes (chars/4) across archived runs."""
    in_toks, out_toks = [], []
    for path in glob.glob("results/run_*/judge_evaluations.jsonl"):
        with open(path) as f:
            for line in f:
                try:
                    j = json.loads(line).get("judge", {})
                except json.JSONDecodeError:
                    continue
                if j.get("prompt"):
                    in_toks.append(len(str(j["prompt"])) / 4)
                    out_toks.append(len(str(j.get("response", ""))) / 4)
    if not in_toks:
        return 200, 120  # fallback
    return sum(in_toks) / len(in_toks), sum(out_toks) / len(out_toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gauntlet-questions", type=int, default=150)
    ap.add_argument("--gauntlet-iterations", type=int, default=3)
    args = ap.parse_args()

    per_query, samples = {}, {}
    for prov, (avg, n) in measure_provider_costs().items():
        per_query[prov], samples[prov] = avg, n

    judge_in, judge_out = measure_judge_tokens()
    judge_in *= JUDGE_TOKEN_BUFFER
    judge_out *= JUDGE_TOKEN_BUFFER
    panel_cost_per_grading = sum(
        judge_in / 1e6 * p["input"] + judge_out / 1e6 * p["output"]
        for p in JUDGE_PRICING.values()
    )

    n_main = args.questions * args.repeats                  # queries per provider
    n_responses_main = n_main * len(PROVIDERS)              # gradings needed
    n_gauntlet = args.gauntlet_questions * args.gauntlet_iterations
    n_responses_gauntlet = n_gauntlet * len(PROVIDERS)

    print("=" * 76)
    print("ONE-SHOT CAMPAIGN COST ESTIMATE")
    print(f"  Main run: {args.questions}Q x {len(PROVIDERS)} providers x {args.repeats} repeats")
    print(f"  Gauntlet: {args.gauntlet_questions}Q x {len(PROVIDERS)} providers x {args.gauntlet_iterations} iterations")
    print("=" * 76)

    print("\nMeasured per-query provider costs (from archived runs):")
    main_provider_total = 0.0
    gauntlet_provider_total = 0.0
    for prov in PROVIDERS:
        avg = per_query.get(prov)
        if avg is None:
            print(f"  {prov:20s}  NO DATA in archives — add manually")
            continue
        scale = PROVIDER_COST_SCALE.get(prov, 1.0)
        avg *= scale
        main_cost = avg * n_main
        gauntlet_cost = avg * n_gauntlet
        main_provider_total += main_cost
        gauntlet_provider_total += gauntlet_cost
        print(f"  {prov:20s}  ${avg:.5f}/query (n={samples[prov]:5d})  main=${main_cost:8.2f}  gauntlet=${gauntlet_cost:7.2f}")

    print(f"\nJudge panel (3 judges, ~{judge_in:.0f} in / ~{judge_out:.0f} out tokens per grading, "
          f"x{JUDGE_TOKEN_BUFFER:.0f} buffer applied):")
    print(f"  panel cost per graded response: ${panel_cost_per_grading:.5f}")
    main_judge = panel_cost_per_grading * n_responses_main
    gauntlet_judge = panel_cost_per_grading * n_responses_gauntlet
    print(f"  main: {n_responses_main} gradings = ${main_judge:.2f}   gauntlet: {n_responses_gauntlet} gradings = ${gauntlet_judge:.2f}")

    # gpt-5.4-nano abstention classification + validation: ~2 tiny calls/response
    nano_per_response = 0.0002
    main_nano = nano_per_response * n_responses_main
    gauntlet_nano = nano_per_response * n_responses_gauntlet
    print(f"\nClassifier/validator (gpt-5.4-nano, ~${nano_per_response}/response): "
          f"main=${main_nano:.2f} gauntlet=${gauntlet_nano:.2f}")

    main_total = main_provider_total + main_judge + main_nano
    gauntlet_total = gauntlet_provider_total + gauntlet_judge + gauntlet_nano
    print("\n" + "=" * 76)
    print(f"  Main one-shot run:   ${main_total:8.2f}")
    print(f"  Gauntlet iterations: ${gauntlet_total:8.2f}")
    print(f"  Contingency (15%):   ${0.15 * (main_total + gauntlet_total):8.2f}")
    print(f"  TOTAL:               ${1.15 * (main_total + gauntlet_total):8.2f}")
    print("=" * 76)


if __name__ == "__main__":
    main()
