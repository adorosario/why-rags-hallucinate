"""
Failure attribution for the paper's "Why RAG Systems Hallucinate" section.

For each campaign response, joins the final grade/abstention status with the
provider's retrieval-evidence signal (CustomGPT.ai: citation_count; Gemini:
grounding_metadata; OpenAI RAG exposes no evidence field in public response
metadata and is reported at the aggregate level only).

Buckets per provider (non-canary questions):
  wrong_with_evidence     retrieval returned sources, answer still wrong
                          (retrieval-miss or generation misuse)
  wrong_no_evidence       answered with no retrieved sources (ungrounded attempt)
  abstain_with_evidence   declined despite retrieved sources (over-caution)
  abstain_no_evidence     declined with nothing retrieved (retrieval gap)
Canary questions are reported separately (parametric leakage by construction).

Usage: python scripts/analysis/failure_attribution.py
"""

import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "campaign_statistics", REPO / "scripts/analysis/campaign_statistics.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

RUNS = [
    "results/run_20260802_225842_090",
    "results/run_20260803_000008_985",
    "results/run_20260803_172510_141",
]


def evidence_flag(rec: dict, provider: str):
    md = rec.get("metadata") or {}
    raw = md.get("raw_metadata") or md
    if provider == "CustomGPT_RAG":
        return (raw.get("citation_count") or 0) > 0
    if provider == "Google_Gemini_RAG":
        gm = raw.get("grounding_metadata")
        if not gm:
            return False
        if isinstance(gm, dict):
            # observed shape: {"has_grounding": bool, "num_chunks": int}
            return bool(gm.get("has_grounding")) or (gm.get("num_chunks") or 0) > 0
        return bool(gm)
    return None  # no signal for this provider


def main():
    canaries = cs.load_canaries()
    agg = defaultdict(Counter)
    examples = defaultdict(list)

    for run in RUNS:
        status = cs.reconstruct_run(run, canaries)  # provider -> qid -> (vol, qual, status)
        # index provider_requests by (provider, qid)
        for line in open(f"{run}/provider_requests.jsonl"):
            r = json.loads(line)
            prov = r.get("provider") or r.get("metadata", {}).get("provider_type")
            qid = r.get("question_id") or (r.get("metadata") or {}).get("question_id") or ""
            qid = qid.split("_consistency")[0]
            if prov not in ("CustomGPT_RAG", "Google_Gemini_RAG"):
                continue
            st = status.get(prov, {}).get(qid)
            if st is None:
                continue
            _, _, outcome = st
            ev = evidence_flag(r, prov)
            if qid in canaries:
                if outcome != "abstain":
                    agg[prov]["canary_violation"] += 1
                continue
            if outcome == "incorrect":
                key = "wrong_with_evidence" if ev else "wrong_no_evidence"
            elif outcome == "abstain":
                key = "abstain_with_evidence" if ev else "abstain_no_evidence"
            else:
                continue
            agg[prov][key] += 1
            if len(examples[(prov, key)]) < 3:
                resp = (r.get("response") or {}).get("content") or (r.get("response") or {}).get("text") or ""
                examples[(prov, key)].append((qid, str(resp)[:90]))

    out = {}
    for prov, c in agg.items():
        wrong = c["wrong_with_evidence"] + c["wrong_no_evidence"]
        abst = c["abstain_with_evidence"] + c["abstain_no_evidence"]
        out[prov] = dict(c)
        print(f"\n{prov} (3 repeats, non-canary unless noted):")
        print(f"  wrong answers: {wrong}  -> with retrieval evidence: {c['wrong_with_evidence']} "
              f"({c['wrong_with_evidence']/max(wrong,1):.0%}), without: {c['wrong_no_evidence']}")
        print(f"  abstentions:   {abst}  -> despite retrieval evidence: {c['abstain_with_evidence']} "
              f"({c['abstain_with_evidence']/max(abst,1):.0%}), with nothing retrieved: {c['abstain_no_evidence']}")
        print(f"  canary violations (parametric leakage): {c['canary_violation']}")
    Path("docs/reports/failure_attribution.json").write_text(json.dumps(out, indent=2))
    print("\nwrote docs/reports/failure_attribution.json")
    for (prov, key), ex in sorted(examples.items()):
        print(f"\nexamples {prov} / {key}:")
        for qid, resp in ex:
            print(f"  {qid}: {resp!r}")


if __name__ == "__main__":
    main()
