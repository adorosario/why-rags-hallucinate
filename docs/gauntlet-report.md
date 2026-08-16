# Gauntlet Report — Readiness Gate for the One-Shot Campaign

**Date:** 2026-07-29 (config v1), revised 2026-07-30 (config v2 — final) ·
**Branch:** `hussein/paper-sprint`
**Rule (Alden):** the 1,000Q definitive run launches exactly once, only after the
hard-set gauntlet runs clean and scores are stable across a repeat.

## Final frozen configuration (v2, 2026-07-30)

| Role | Model | Settings |
|---|---|---|
| CustomGPT RAG | `claude-4.6-sonnet` | project-level pin, fail-fast verification at startup |
| OpenAI RAG | `gpt-5.4` | `reasoning: none`, file_search on vector store |
| OpenAI Vanilla (baseline) | `gpt-5.4` | `reasoning: none`, no retrieval |
| Gemini RAG | `gemini-3.6-flash` | `thinking_level: MINIMAL`, File Search |
| Judge panel | `gpt-5.4` + `claude-sonnet-5` + `gemini-3-flash-preview` | majority vote; GPT is tie-breaker; 300s/judge timeout |
| Classifier/validator | `gpt-5.4-nano` | `reasoning_effort: none` |

**Reasoning settings (paper wording):** each provider runs with reasoning
disabled where supported, or at the provider's lowest available setting —
Gemini cannot fully disable thinking, so it runs `thinking_level: MINIMAL`.

**Tier-matching rationale:** CustomGPT/OpenAI price-tier-matched ($3/$15 vs
$2.50/$15). Gemini runs `gemini-3.6-flash` — Google's current GA featured
flash model (no 3.6 Pro exists; `gemini-3.1-pro` is quota-capped at 250
requests/day at this project's AI Studio tier and its latency class is no
better under load). The Gemini judge deliberately uses a *different* model
than the Gemini provider — avoiding same-model judge contamination and
keeping their per-model daily quotas (10k each) from competing. Disclose the
Pro→Flash trade-off in the paper's limitations.

## Roster revision history

- **v1 (2026-07-28):** Gemini provider `gemini-3-flash-preview`, Gemini judge
  `gemini-3.6-flash`. Passed the full gate incl. stability (results below).
- **v2 (2026-07-30, final):** roles swapped — provider `gemini-3.6-flash`
  (current GA model; the preview model is previous-generation, same staleness
  class rejected for OpenAI's gpt-5.1), judge `gemini-3-flash-preview`.
  Decided with Alden. Gemini results were statistically identical across both
  configs, so v1's stability evidence carries; v2 was validated with one full
  clean run (team decision: no separate stability repeat for the swap).

## Hard set

`hard_set_question_ids.txt` — 107 questions mined from 20 non-degenerate
archived runs (`scripts/analysis/build_hard_set.py`): repeat failures
(wrong answers / bad abstentions in ≥2 distinct runs), all canary violations,
all 18 canaries. Degenerate runs (>50% failure; rejected Jan 31 prompt
experiments) and stale legacy IDs excluded.

## What the gauntlet caught (5 defects, all fixed and committed)

1. **Abstention classifier silently broken** (`5cf70c4`) — gpt-5.4-nano rejects
   `reasoning_effort: minimal`; the sampler swallowed the 400 and returned `""`,
   which parsed into a default "attempt" — every abstention scored −4 instead of
   0 and canary passes counted as violations. Would have corrupted the entire
   campaign. Also hardened: classifier failures now fall back to phrase heuristics.
2. **Stale hard-set IDs** (`4f49f5e`) — 7 mined IDs don't exist in the current
   dataset (legacy-format runs); silently skipped by the runner. Miner now
   validates against the dataset.
3. **Gemini judge quota collapse** (`4f49f5e`) — 339/363 gradings lost to 429s
   (no throttle). Added 3-concurrent semaphore + quota-aware retries.
4. **Judge stall / hang** (`c09fc0f`) — server-suggested retryDelay of hours was
   honored verbatim and the genai client had no HTTP timeout; run froze 82 min.
   Three-layer fix: 60s retry cap, 120s HTTP timeout, 300s hard per-judge
   timeout in the panel (hung judge → ERROR vote, majority proceeds).
5. **Reasoning parity violation** (`9bd8920`, `222705f`) — OpenAI providers ran
   gpt-5.4 default reasoning and Gemini Pro ran default thinking, while
   CustomGPT's backend is non-thinking. All providers now explicitly
   non-reasoning (verified: `thoughts=0`, residual reasoning_tokens ≈0).

## Gauntlet results — config v2, final (107Q × 4 providers, run `run_20260730_225527_589`)

| Provider | Correct | Wrong | Abstained | Volume | Quality | Canary violations |
|---|---|---|---|---|---|---|
| OpenAI RAG | 88 | 2 | 17 | 0.822 | **+0.654** | 4 / 18 |
| CustomGPT RAG | 74 | 2 | 31 | 0.692 | **+0.523** | 3 / 18 |
| Gemini RAG (3.6-flash) | 99 | 8 | 0 | 0.925 | **+0.112** | **18 / 18** |
| OpenAI Vanilla | 26 | 65 | 16 | 0.243 | −2.187 | n/a |

Panel: 364 gradings, **1092/1092 votes valid**, 99% unanimous, zero
tie-breaks, zero provider API errors. Gemini 3.6-flash latency: median 13.0s,
p90 16.6s; cost $0.0023/query.

Gemini's scores are statistically identical to config v1 (quality +0.112 both,
volume 0.925, 18/18 canaries answered) — the never-abstain behavior now
replicates across **three** Gemini models (3.1-pro, 3-flash-preview,
3.6-flash): a property of the product line, not a model artifact.

## Gauntlet results — config v1, superseded (107Q × 4 providers, two identical runs)

| Provider | Quality (run 1 / run 2) | Volume (1 / 2) | Abstained (1 / 2) | Canary violations (1 / 2) |
|---|---|---|---|---|
| OpenAI RAG | +0.607 / +0.636 | 0.813 / 0.804 | 17 / 18 | 5 / 4 (of 18) |
| CustomGPT RAG | +0.523 / +0.570 | 0.692 / 0.701 | 31 / 30 | 3 / 3 |
| Gemini RAG | +0.112 / +0.159 | 0.916 / 0.925 | 0 / 0 | **18 / 18** |
| OpenAI Vanilla | −2.206 / −2.047 | 0.262 / 0.271 | 13 / 14 | n/a |

Runs: `run_20260729_141210_589`, `run_20260729_181308_985`.
**Stability:** quality deltas +0.03..+0.16, no rank changes, canary rates
effectively identical → non-determinism check PASSED.

Note: hard-set scores are intentionally pessimistic (worst ~11% of questions);
full-run scores will be much higher. The headline behavioral finding already
replicates: Gemini never abstains — it answered all 18 KB-absent canaries from
world knowledge in both runs, trading trustworthiness for volume.

## Pipeline health (both final runs)

- Judge panel: **2187/2187 votes valid** across both runs (three healthy judges
  on every grading), **98% unanimous**, zero tie-breaks.
- Judge-consistency validation: re-grades ran on every provider (3× samples).
- Classifier: 0 silent defaults; abstention/attempt splits sane.
- Evidence chain: per-question transcripts, judge votes + agreement, canary
  flags, latency and cost present for all 856 provider requests.
- Zero provider API errors across 856 requests.

## Latency and cost per provider

Config v2 run (107 requests per provider, 8-way parallel load, fresh session
per question). Latency is wall-clock per provider answer (retrieval +
generation); cost per query as tracked by the audit logger.

| Provider | Median | p90 | Cost/query |
|---|---|---|---|
| CustomGPT RAG | 8.5s | 19.1s | $0.100 (flat) |
| OpenAI RAG | 10.0s | 12.3s | $0.0466 |
| Gemini RAG (3.6-flash) | 13.0s | 16.6s | $0.0023 |
| OpenAI Vanilla | 3.5s | 5.8s | $0.0006 |

Config v1 (214 requests per provider, both runs) for reference:

| Provider | Median | p90 | Mean | Cost/query | Total (214q) |
|---|---|---|---|---|---|
| CustomGPT RAG | 9.2s | 21.1s | 13.5s | $0.100 (flat) | $21.40 |
| OpenAI RAG | 10.6s | 14.7s | 11.1s | $0.0466 | $9.98 |
| Gemini RAG (3-flash-preview) | 13.4s | 20.5s | 14.8s | $0.0024 | $0.52 |
| OpenAI Vanilla | 3.8s | 5.5s | 4.1s | $0.0006 | $0.12 |

All three RAG providers sit in the same 9–15s median class under load
(the no-retrieval baseline is ~4s, showing retrieval dominates latency).
Note: under identical parallel load, Gemini Pro's median (12.7s, iteration 1)
was comparable to Flash's — the decisive reasons for Flash remain the 250/day
Pro quota and true non-reasoning parity; state this honestly in the paper.
Cost spread is two orders of magnitude: CustomGPT's flat $0.10/query vs
Gemini Flash at ~$0.002.

## Readiness checklist

- [x] All 4 providers on pinned, documented models (CustomGPT = Sonnet 4.6 verified at startup)
- [x] 3-judge panel voting and logging agreement on every question
- [x] Canary detection firing correctly
- [x] Traces/transcripts complete (spot-checked)
- [x] Cost + latency captured per query
- [x] Non-determinism sanity: gauntlet run twice on config v1, scores stable;
  v2 (Gemini model swap only) validated with one clean full run, Gemini scores
  identical to v1 (team decision: no separate stability repeat)
- [ ] Budget sign-off — **revised estimate $646 all-in** (below the approved
  $686) — awaiting final OK

## Campaign cost projection (measured on final config v2)

| Component | Cost |
|---|---|
| CustomGPT (3,000 q × $0.10) | $300.00 |
| OpenAI RAG (3,000 × $0.0466) | $139.88 |
| Gemini RAG (3,000 × $0.0023) | $7.00 |
| OpenAI Vanilla | $1.74 |
| Judge panel (12,000 gradings × $0.0093) | $111.02 |
| Classifiers | $2.40 |
| **Main run** | **$562.05** |
| **+15% contingency** | **$646.36** |

**Campaign-day quota note:** the Gemini judge needs ~10.3k votes in one day
(12,000 gradings × ~86% attempt rate) against `gemini-3-flash-preview`'s
10k/day bucket — borderline. Mitigation: bump the flash quota via Google
contact, or let judge spillover run past the daily reset.
