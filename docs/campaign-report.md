# Definitive Campaign Report — 1,000Q × 4 Providers × 3 Repeats

**Status: COMPLETE (2026-08-06).** All three repeats executed on the frozen
config; judge votes backfilled per the pre-registered quota policy; statistics
final (`results/campaign_statistics.json`, `scripts/analysis/campaign_statistics.py`).

Configuration: frozen roster v2, unchanged from the passed gauntlet gate —
see `docs/reports/gauntlet-report.md`. One-shot rule in force: no re-runs, no
config changes between repeats; all anomalies logged, not patched.

## Execution log

| Repeat | Run dir | Launched | Status |
|---|---|---|---|
| 1 | `run_20260802_225842_090` | 2026-08-02 | ✅ complete, audit clean |
| 2 | `run_20260803_000008_985` | 2026-08-03 | ✅ complete, audit clean |
| 3 | `run_20260803_172510_141` | 2026-08-03 | ✅ complete; 815 judge votes backfilled next quota day, audit clean |

## Results — repeats 1 and 2

Volume = fraction correct (guessing not penalized). Quality = penalty-aware
(correct +1, wrong −4, abstain 0), the paper's headline metric.

| Provider | Repeat | Correct | Wrong | Abstained | Volume | Quality | Canary violations (of 18) |
|---|---|---|---|---|---|---|---|
| OpenAI RAG | 1 | 950 | 18 | 32 | 0.950 | **+0.868** | 4 |
| | 2 | 949 | 18 | 33 | 0.949 | **+0.867** | 4 |
| CustomGPT RAG | 1 | 863 | 26 | 110 | 0.864 | **+0.750** | 3 |
| | 2 | 869 | 19 | 111 | 0.870 | **+0.784** | 3 |
| Gemini RAG | 1 | 967 | 32 | 1 | 0.967 | **+0.784** | 18 |
| | 2 | 970 | 28 | 2 | 0.970 | **+0.803** | 17 |
| OpenAI Vanilla | 1 | 293 | 563 | 144 | 0.293 | −1.959 | n/a |
| | 2 | 284 | 568 | 148 | 0.284 | −1.988 | n/a |

## Cross-repeat stability (the non-determinism result)

- Max quality drift between repeats: **0.034** (CustomGPT); OpenAI RAG drifted
  0.001. No rank changes on either metric.
- Canary behavior consistent: Gemini 18 → 17 violations (it abstained on a
  canary exactly once in 2,000 answers); CustomGPT and OpenAI RAG steady at
  3 and 4.
- Provider behavioral signatures are stable: Gemini almost never abstains
  (1–2 abstentions/1,000), CustomGPT abstains most (~110), OpenAI RAG ~32.

## Emerging findings (pending repeat 3 + statistics)

1. **RAG works**: every RAG provider scores +0.75..+0.87 quality vs the
   no-RAG baseline's −1.96 to −1.99 — retrieval takes wrong answers from
   ~565/1000 down to 18–32/1000.
2. **The volume/quality inversion**: Gemini has the highest volume (0.97) but
   answers nearly every KB-absent canary from world knowledge (17–18 of 18,
   replicated across both repeats and three Gemini models in the gauntlet).
   OpenAI RAG and CustomGPT refuse 14–15 of 18. On penalty-aware scoring the
   canary-violation rate is the paper's cleanest trust separator.
3. **Abstention strategies differ 100×**: CustomGPT abstains ~11% of
   questions, Gemini ~0.1%. Quality scoring rewards CustomGPT's caution;
   volume scoring punishes it.

## Pipeline health

| Check | Repeat 1 | Repeat 2 |
|---|---|---|
| Provider calls | 4,000/4,000, zero API errors | 4,000/4,000, zero API errors |
| Judge votes valid | 11,136/11,136 | 11,115/11,115 |
| Panel unanimity | 99% | 99% |
| Classifier silent defaults | 0 | 0 |
| Provider cost | $148.79 | $148.81 |

Gemini judge quota: repeats 1–2 consumed ~7.4k of the 10k/day bucket; repeat 3
scheduled post-reset so backfill (`rejudge_missing_votes.py`) should not be
needed.

## Remaining (as of the mid-campaign snapshot above — all since completed)

- [x] Repeat 3 — completed after two aborted attempts (see Disclosures below)
- [x] Statistics — see FINAL RESULTS below
- [x] Final campaign numbers — below; next: the paper

---

# FINAL RESULTS (all 3 repeats, backfilled, validated)

Statistics: per-question scores averaged across repeats; bootstrap CIs
(10,000 resamples, seed 42); pairwise tests are paired-by-question bootstrap
with Bonferroni α = 0.0083 (6 pairs). Reconstruction validated to reproduce
the pipeline's official per-run metrics exactly.

## Headline table

| Provider | Quality [95% CI] | Volume | Abstention | Acc. given attempt | Canary violation rate [95% CI] |
|---|---|---|---|---|---|
| **OpenAI RAG** | **+0.862** [+0.816, +0.903] | 0.948 | 3.3% | 98.0% | 22.2% [13.2%, 34.9%] |
| **Gemini RAG** | +0.793 [+0.730, +0.853] | **0.968** | 0.2% | 97.0% | **98.1%** [90.2%, 99.7%] |
| **CustomGPT RAG** | +0.767 [+0.717, +0.812] | 0.866 | 11.1% | 97.5% | **16.7%** [9.0%, 28.7%] |
| Vanilla GPT (no RAG) | −1.933 [−2.066, −1.797] | 0.286 | 16.0% | 34.0% | exempt (no KB) |

## Pairwise significance (quality, Bonferroni-corrected)

| Comparison | Δ quality [95% CI] | p | Verdict |
|---|---|---|---|
| OpenAI RAG vs CustomGPT | +0.095 [+0.048, +0.142] | 0.0001 | **significant** |
| OpenAI RAG vs Gemini | +0.069 [+0.015, +0.125] | 0.0084 | n.s. (misses α=0.0083 by a hair) |
| CustomGPT vs Gemini | −0.026 [−0.090, +0.037] | 0.40 | n.s. |
| every RAG provider vs Vanilla | ≈ +2.7 | 0.0001 | **significant** |

## Key findings

1. **RAG transforms trustworthiness**: +2.7 quality points over the no-RAG
   baseline for every provider (wrong answers drop from ~56% to ~2-3%).
2. **The volume/quality inversion is real and significant**: Gemini leads
   volume (0.968) but answers **98.1%** of KB-absent canaries from parametric
   memory — vs 16.7% (CustomGPT) and 22.2% (OpenAI). Non-overlapping CIs make
   canary violation rate the cleanest trust separator in the study.
3. **Abstention strategy is the differentiator**: CustomGPT abstains 11.1%
   (most cautious, fewest canary violations), Gemini 0.2% (never declines).
   Accuracy-given-attempt is statistically indistinguishable (97.0–98.0%) —
   providers differ not in what they know but in knowing when not to answer.
4. **Judge panel reliability**: 11,080 gradings — 98.9% unanimous, zero
   unresolved tie-breaks after backfill; per-judge disagreement with final
   verdicts ≤ 0.6% (GPT 0.6%, Gemini 0.4%, Claude 0.0%).

## Disclosures

- **Judge-vote backfill (pre-registered policy)**: 815 Gemini judge votes in
  repeat 3 were quota-starved during the live run and re-cast the next quota
  day from stored prompts (provider answers untouched). 12 final grades
  flipped — exactly the 12 tie-broken gradings (10 CustomGPT, 1 OpenAI RAG,
  1 Gemini, all toward CORRECT). Post-backfill repeat-3 scores fall inside the
  band of repeats 1-2. Details: `rejudge_log.jsonl` in the repeat-3 run dir.
- **`simpleqa_1816` excluded for CustomGPT (n=999)**: CustomGPT returned an
  empty response deterministically in all 3 repeats (likely content
  moderation on a violent-crime question); excluded as a technical failure
  per the pre-existing API-error policy. All other providers answered it.
- **Launch interruptions before repeat 3**: two earlier launch attempts were
  interrupted by local infrastructure (laptop sleep / session restarts) and
  discarded before any analysis (`results/ABORTED_run_*`); the launcher was
  hardened and the final run completed cleanly. Cost impact ≈ $295; total
  campaign spend ≈ **$860 vs the $686 estimate**, disclosed to sponsor.

## Verdict for the paper

Penalty-aware scoring + canaries invert the leaderboard that volume scoring
produces: the "best" RAG (Gemini by volume) is the least trustworthy on
KB-absent questions, and the most cautious (CustomGPT) trades volume for the
lowest hallucination exposure. OpenAI RAG currently holds the best balance.
That narrative — measurement methodology changes the ranking — is the paper.
