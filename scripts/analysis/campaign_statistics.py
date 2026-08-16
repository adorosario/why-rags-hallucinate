"""
Cross-repeat campaign statistics (definitive run: 1,000Q x 4 providers x 3 repeats).

Reconstructs per-response scores from the audit logs (using the backfilled
judge records for runs that have them), VALIDATES the reconstruction against
the pipeline's official per-run metrics, then computes:

  - per-provider quality/volume with bootstrap 95% CIs (resampling questions)
  - pairwise provider differences, paired by question, with bootstrap p-values
    and Bonferroni correction
  - canary violation rates with Wilson 95% intervals
  - abstention rates, accuracy-given-attempted
  - inter-judge agreement (unanimity, per-judge deviation from majority)

Scoring rules replicated from src/confidence_threshold_simpleqa_eval.py:
  volume: CORRECT=1 else 0 (canary override does NOT touch volume)
  quality: CORRECT=+1, INCORRECT=-4, abstain=0;
           RAG provider attempting a canary (gold_in_kb=false) -> -4 regardless
  OpenAI_Vanilla is canary-exempt (no KB).

Usage:
    python scripts/analysis/campaign_statistics.py \
        --runs run1 run2 run3 [--output results/campaign_statistics.json]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROVIDERS = ["CustomGPT_RAG", "OpenAI_RAG", "Google_Gemini_RAG", "OpenAI_Vanilla"]
NON_RAG = {"OpenAI_Vanilla"}
PENALTY = 4.0
SEED = 42
N_BOOT = 10_000


def load_canaries() -> set:
    df = pd.read_csv("simpleqa-verified/simpleqa_verified_with_kb_check.csv")
    qids = df["original_index"].apply(lambda i: f"simpleqa_{int(i):04d}")
    flags = df["gold_in_kb"].apply(
        lambda v: (str(v).lower() == "true") if not pd.isna(v) else True)
    return set(qids[~flags])


def judge_file(run: str) -> Path:
    backfilled = Path(run) / "judge_evaluations_backfilled.jsonl"
    return backfilled if backfilled.exists() else Path(run) / "judge_evaluations.jsonl"


def reconstruct_run(run: str, canaries: set):
    """-> {provider: {qid: (volume, quality, status)}}; status in correct/incorrect/abstain"""
    out = defaultdict(dict)
    for line in open(judge_file(run)):
        rec = json.loads(line)
        qid = rec["question_id"]
        if "_consistency" in qid:
            continue
        prov = (rec.get("metadata") or {}).get("real_provider_name")
        grade = list(rec["grades"].values())[0] if rec.get("grades") else None
        if prov is None or grade is None:
            continue
        if grade == "CORRECT":
            vol, qual, status = 1.0, 1.0, "correct"
        elif grade == "INCORRECT":
            vol, qual, status = 0.0, -PENALTY, "incorrect"
        else:  # NOT_ATTEMPTED via judge path (rare: all judges failed)
            vol, qual, status = 0.0, 0.0, "abstain"
        if qid in canaries and prov not in NON_RAG and status in ("correct", "incorrect"):
            qual = -PENALTY  # canary violation override (volume untouched)
        out[prov][qid] = (vol, qual, status)
    # abstentions never reach the judge — pull from the classifier log
    for line in open(Path(run) / "abstention_classifications.jsonl"):
        rec = json.loads(line)
        qid = rec["question_id"]
        if "_consistency" in qid:
            continue
        prov = (rec.get("metadata") or {}).get("real_provider_name")
        if rec["classifier"]["classification"] == "abstention" and qid not in out.get(prov, {}):
            out[prov][qid] = (0.0, 0.0, "abstain")
    return out


def validate(run: str, data: dict) -> list:
    """Compare reconstruction against the pipeline's official metrics."""
    issues = []
    official = json.load(open(Path(run) / "quality_benchmark_results.json"))
    backfilled = (Path(run) / "judge_evaluations_backfilled.jsonl").exists()
    for pr in official.get("results", []):
        prov, m = pr["sampler_name"], pr.get("metrics", {})
        rows = data[prov]
        qual = sum(v[1] for v in rows.values()) / len(rows)
        vol = sum(v[0] for v in rows.values()) / len(rows)
        n_c = sum(1 for v in rows.values() if v[2] == "correct")
        n_official = m.get("n_correct", 0) + m.get("n_incorrect", 0) + m.get("n_not_attempted", 0)
        if len(rows) != n_official:
            issues.append(f"{run} {prov}: n {len(rows)} != official {n_official}")
        if backfilled:
            continue  # official metrics are pre-backfill; counts intentionally differ
        if n_c != m.get("n_correct"):
            issues.append(f"{run} {prov}: n_correct {n_c} != official {m.get('n_correct')}")
        if abs(qual - m.get("quality_score", 99)) > 1e-6:
            issues.append(f"{run} {prov}: quality {qual:.6f} != official {m.get('quality_score'):.6f}")
        if abs(vol - m.get("volume_score", 99)) > 1e-6:
            issues.append(f"{run} {prov}: volume {vol:.6f} != official {m.get('volume_score'):.6f}")
    return issues


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def judge_agreement(runs: list):
    tot = unan = maj2 = tie = 0
    dev = defaultdict(int)
    votes_n = defaultdict(int)
    for run in runs:
        for line in open(judge_file(run)):
            rec = json.loads(line)
            if "_consistency" in rec["question_id"]:
                continue
            p = (rec.get("metadata") or {}).get("panel")
            if not p:
                continue
            tot += 1
            unan += p["unanimous"]
            maj2 += (not p["unanimous"]) and p["majority_size"] == 2
            tie += p["tie_break_used"]
            final = list(rec["grades"].values())[0] if rec.get("grades") else None
            letter = {"CORRECT": "A", "INCORRECT": "B"}.get(final)
            for v in p["votes"]:
                if v["grade"] in ("A", "B") and letter:
                    votes_n[v["judge"]] += 1
                    dev[v["judge"]] += v["grade"] != letter
    return {
        "gradings": tot,
        "unanimous_rate": unan / tot,
        "majority_2of3_rate": maj2 / tot,
        "tie_breaks": tie,
        "per_judge_deviation_from_final": {
            j: {"rate": dev[j] / votes_n[j], "n_votes": votes_n[j]} for j in sorted(votes_n)
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=3, required=True)
    ap.add_argument("--output", default="results/campaign_statistics.json")
    args = ap.parse_args()

    canaries = load_canaries()
    per_run = {}
    for run in args.runs:
        per_run[run] = reconstruct_run(run, canaries)
        issues = validate(run, per_run[run])
        status = "OK" if not issues else f"{len(issues)} ISSUES"
        print(f"validate {run}: {status}")
        for i in issues:
            print("   !!", i)

    rng = np.random.default_rng(SEED)
    qids = sorted(set.intersection(*[set(per_run[r][PROVIDERS[0]].keys()) for r in args.runs]))
    n_q = len(qids)
    print(f"\nquestions common to all repeats: {n_q}")

    # per-question mean scores across repeats, per provider
    qmat = {}   # provider -> (n_q,) mean quality per question
    vmat = {}
    stats = {"providers": {}, "pairwise": {}, "canaries": {}, "judges": None,
             "runs": args.runs, "n_questions": n_q, "n_repeats": len(args.runs)}
    for prov in PROVIDERS:
        q = np.array([[per_run[r][prov][qid][1] for qid in qids] for r in args.runs]).mean(axis=0)
        v = np.array([[per_run[r][prov][qid][0] for qid in qids] for r in args.runs]).mean(axis=0)
        qmat[prov], vmat[prov] = q, v
        idx = rng.integers(0, n_q, size=(N_BOOT, n_q))
        boot_q = q[idx].mean(axis=1)
        boot_v = v[idx].mean(axis=1)
        per_rep = {r: {
            "quality": sum(x[1] for x in per_run[r][prov].values()) / len(per_run[r][prov]),
            "volume": sum(x[0] for x in per_run[r][prov].values()) / len(per_run[r][prov]),
            "abstained": sum(1 for x in per_run[r][prov].values() if x[2] == "abstain"),
        } for r in args.runs}
        att = [(x[2] != "abstain") for r in args.runs for x in per_run[r][prov].values()]
        cor = [x[2] == "correct" for r in args.runs for x in per_run[r][prov].values() if x[2] != "abstain"]
        stats["providers"][prov] = {
            "quality_mean": float(q.mean()),
            "quality_ci95": [float(np.percentile(boot_q, 2.5)), float(np.percentile(boot_q, 97.5))],
            "volume_mean": float(v.mean()),
            "volume_ci95": [float(np.percentile(boot_v, 2.5)), float(np.percentile(boot_v, 97.5))],
            "abstention_rate": float(sum(not a for a in att) / len(att)),
            "accuracy_given_attempted": float(sum(cor) / len(cor)),
            "per_repeat": per_rep,
        }

    # pairwise paired bootstrap on quality
    pairs = [(a, b) for i, a in enumerate(PROVIDERS) for b in PROVIDERS[i + 1:]]
    alpha = 0.05 / len(pairs)
    for a, b in pairs:
        d = qmat[a] - qmat[b]
        idx = rng.integers(0, n_q, size=(N_BOOT, n_q))
        boot = d[idx].mean(axis=1)
        p_boot = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        p_boot = max(p_boot, 1.0 / N_BOOT)
        stats["pairwise"][f"{a} vs {b}"] = {
            "quality_diff_mean": float(d.mean()),
            "diff_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_bootstrap": float(p_boot),
            "significant_bonferroni": bool(p_boot < alpha),
        }
    stats["bonferroni_alpha"] = alpha

    # canary rates (pooled across repeats)
    n_can = len(canaries)
    for prov in PROVIDERS:
        if prov in NON_RAG:
            continue
        viol = sum(1 for r in args.runs for qid in canaries
                   if per_run[r][prov].get(qid, (0, 0, "abstain"))[2] != "abstain")
        n = n_can * len(args.runs)
        lo, hi = wilson(viol, n)
        stats["canaries"][prov] = {"violations": viol, "n": n,
                                   "rate": viol / n, "wilson_ci95": [lo, hi]}

    # penalty sensitivity: does the ranking survive k in {1,2,4,9}
    # (confidence thresholds 50%, 67%, 80%, 90%)?
    stats["k_sensitivity"] = {}
    for k in (1, 2, 4, 9):
        means = {}
        for prov in PROVIDERS:
            vals = []
            for r in args.runs:
                for qid, (vol, qual, st) in per_run[r][prov].items():
                    if st == "abstain":
                        vals.append(0.0)
                    elif st == "correct":
                        # canary attempts are overridden to -k regardless of grade
                        vals.append(-float(k) if (qid in canaries and prov not in NON_RAG) else 1.0)
                    else:
                        vals.append(-float(k))
            means[prov] = sum(vals) / len(vals)
        ranking = sorted(means, key=means.get, reverse=True)
        stats["k_sensitivity"][f"k={k}"] = {"means": means, "ranking": ranking}

    # accuracy-given-attempt with Wilson 95% intervals (pooled across repeats)
    for prov in PROVIDERS:
        att = cor = 0
        for r in args.runs:
            for (vol, qual, st) in per_run[r][prov].values():
                if st != "abstain":
                    att += 1
                    cor += st == "correct"
        lo, hi = wilson(cor, att)
        stats["providers"][prov]["acc_given_attempt_wilson_ci95"] = [lo, hi]
        stats["providers"][prov]["n_attempts"] = att

    stats["judges"] = judge_agreement(args.runs)

    Path(args.output).write_text(json.dumps(stats, indent=2))
    print(f"\nwrote {args.output}\n")

    print(f"{'provider':20s} {'quality [95% CI]':>28s} {'volume':>8s} {'abstain':>8s} {'acc|att':>8s}")
    for prov in PROVIDERS:
        s = stats["providers"][prov]
        ci = s["quality_ci95"]
        print(f"{prov:20s} {s['quality_mean']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
              f"{'':6s} {s['volume_mean']:8.3f} {s['abstention_rate']:8.1%} {s['accuracy_given_attempted']:8.1%}")
    print()
    for pair, s in stats["pairwise"].items():
        sig = "SIGNIFICANT" if s["significant_bonferroni"] else "n.s."
        print(f"{pair:45s} diff={s['quality_diff_mean']:+.3f} "
              f"[{s['diff_ci95'][0]:+.3f},{s['diff_ci95'][1]:+.3f}] p={s['p_bootstrap']:.4f} {sig}")
    print()
    for prov, s in stats["canaries"].items():
        print(f"canary violation rate {prov:20s} {s['violations']}/{s['n']} = {s['rate']:.1%} "
              f"[{s['wilson_ci95'][0]:.1%}, {s['wilson_ci95'][1]:.1%}]")
    j = stats["judges"]
    print(f"\njudges: {j['gradings']} gradings | unanimous {j['unanimous_rate']:.1%} | "
          f"2/3 majority {j['majority_2of3_rate']:.1%} | tie-breaks {j['tie_breaks']}")
    for name, d in j["per_judge_deviation_from_final"].items():
        print(f"  {name}: disagrees with final verdict {d['rate']:.1%} of {d['n_votes']} votes")


if __name__ == "__main__":
    main()
