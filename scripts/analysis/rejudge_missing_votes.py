"""
Backfill judge votes lost to quota exhaustion (pre-registered repair policy).

If a judge (typically Gemini) runs out of daily quota mid-campaign, its votes
are recorded as ERROR and the panel proceeds on the remaining judges' majority.
This script completes the record afterwards WITHOUT touching provider answers:

  1. Scans judge_evaluations.jsonl for panel gradings where the target judge's
     vote is ERROR/INVALID.
  2. Re-casts ONLY those votes, deterministically, from the verbatim judge
     prompt stored in the audit log (the provider answer is never regenerated).
  3. Re-tallies each panel with the exact same rules as the live run
     (src.judge_panel.tally_votes) and writes corrected records to
     judge_evaluations_backfilled.jsonl (original file is never modified).
  4. Logs every recast to rejudge_log.jsonl and prints a summary, including
     any FINAL GRADE FLIPS — these are only possible where the live run used a
     tie-break (a 2-0 majority cannot be overturned by a third vote) and must
     be disclosed and reflected in the final statistics.

Usage:
    python scripts/analysis/rejudge_missing_votes.py --run-dir results/run_X [--judge gemini] [--dry-run]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.judge_panel import build_default_panel, parse_judge_json, tally_votes

CHOICE_LETTER_TO_STRING = {"A": "CORRECT", "B": "INCORRECT"}


def recast_vote(sampler, judge_name: str, prompt: str) -> dict:
    """Re-invoke a single judge on the stored grading prompt."""
    vote = {"judge": judge_name, "model": getattr(sampler, "model", "?"),
            "backfilled_at": datetime.utcnow().isoformat()}
    try:
        raw = sampler([sampler._pack_message(role="user", content=prompt)])
        data = parse_judge_json(raw)
        grade = str(data.get("grade", "")).strip().upper()
        vote["grade"] = grade if grade in ("A", "B") else "INVALID"
        vote["confidence"] = float(data.get("confidence", 0.0) or 0.0)
        vote["reasoning"] = data.get("reasoning", "")
        vote["consistency_check"] = data.get("consistency_check", "")
        vote["raw_response"] = raw
    except Exception as e:
        vote["grade"] = "ERROR"
        vote["confidence"] = 0.0
        vote["reasoning"] = ""
        vote["error"] = f"backfill failed: {e}"
    return vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--judge", default="gemini", help="judge name whose ERROR votes to backfill")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run = Path(args.run_dir)
    src_path = run / "judge_evaluations.jsonl"
    out_path = run / "judge_evaluations_backfilled.jsonl"
    log_path = run / "rejudge_log.jsonl"

    sampler = None
    if not args.dry_run:
        panel = build_default_panel()
        by_name = dict(panel.judges)
        if args.judge not in by_name:
            raise SystemExit(f"unknown judge {args.judge!r}; panel has {list(by_name)}")
        sampler = by_name[args.judge]

    n_records = n_targets = n_recast = n_failed = 0
    flips = []
    out_lines, log_lines = [], []

    for line in open(src_path):
        rec = json.loads(line)
        n_records += 1
        panel_data = (rec.get("metadata") or {}).get("panel")
        bad = None
        if panel_data:
            bad = next((v for v in panel_data["votes"]
                        if v["judge"] == args.judge and v["grade"] in ("ERROR", "INVALID")), None)
        if not bad:
            out_lines.append(line.rstrip("\n"))
            continue

        n_targets += 1
        prompt = (rec.get("judge") or {}).get("prompt")
        if args.dry_run or not prompt:
            if not prompt:
                print(f"  !! no stored prompt for {rec.get('question_id')} — cannot backfill")
            out_lines.append(line.rstrip("\n"))
            continue

        new_vote = recast_vote(sampler, args.judge, prompt)
        if new_vote["grade"] in ("ERROR", "INVALID"):
            n_failed += 1
            out_lines.append(line.rstrip("\n"))
            log_lines.append(json.dumps({"question_id": rec.get("question_id"),
                                         "status": "failed", "vote": new_vote}))
            continue

        n_recast += 1
        old_final = list(rec.get("grades", {}).values())[0] if rec.get("grades") else None
        votes = [new_vote if v["judge"] == args.judge else v for v in panel_data["votes"]]
        tallied = tally_votes(votes, n_judges=len(votes))
        new_letter = tallied["grade"]
        new_final = CHOICE_LETTER_TO_STRING.get(new_letter, "NOT_ATTEMPTED")

        # Update the record: votes, tally metadata, grades, combined reasoning
        rec["metadata"]["panel"].update({k: v for k, v in tallied["panel"].items() if k != "votes"})
        rec["metadata"]["panel"]["votes"] = [
            {k: v for k, v in vote.items() if k != "raw_response"} for vote in votes
        ]
        rec["metadata"]["panel"]["backfilled"] = True
        if rec.get("grades"):
            rec["grades"] = {k: new_final for k in rec["grades"]}
        if rec.get("judge") is not None:
            rec["judge"]["reasoning"] = tallied["reasoning"]

        flipped = old_final is not None and old_final != new_final
        if flipped:
            flips.append((rec.get("question_id"),
                          (rec.get("metadata") or {}).get("real_provider_name"),
                          old_final, new_final))
        out_lines.append(json.dumps(rec))
        log_lines.append(json.dumps({"question_id": rec.get("question_id"),
                                     "status": "recast", "new_grade": new_vote["grade"],
                                     "old_final": old_final, "new_final": new_final,
                                     "flipped": flipped}))

    print(f"records: {n_records} | ERROR votes by '{args.judge}': {n_targets} | "
          f"recast: {n_recast} | failed: {n_failed}")
    if args.dry_run:
        print("dry run — nothing written")
        return
    out_path.write_text("\n".join(out_lines) + "\n")
    if log_lines:
        log_path.write_text("\n".join(log_lines) + "\n")
    print(f"wrote {out_path.name} (+ {log_path.name})")
    if flips:
        print(f"\nFINAL GRADE FLIPS ({len(flips)}) — reflect in final stats and disclose:")
        for qid, prov, old, new in flips:
            print(f"  {qid} [{prov}]: {old} -> {new}")
    else:
        print("no final grade flips (all backfilled panels kept their majority)")


if __name__ == "__main__":
    main()
