#!/usr/bin/env python3
"""Fetch MySQL prompt data for forensics analysis.

This script runs in the customgpt-response-debugger container which has MySQL access.
It reads the prompt IDs extracted by customgpt_retrieval_forensics.py and fetches
the corresponding openai_prompt (full retrieval context) from prompt_histories.

Usage (from simple-evals project root):
  1. First extract IDs:
     docker compose run --rm simple-evals python scripts/analysis/customgpt_retrieval_forensics.py \
       --run-dir results/run_XXX --extract-ids

  2. Then fetch MySQL data (from response-debugger):
     cd ~/quick-and-dirty/customgpt-response-debugger
     docker compose run --rm \
       -v /home/adorosario/quick-and-dirty/simple-evals/results:/results \
       dev python /results/fetch_mysql_forensics.py /results/run_XXX

  3. Then analyze:
     docker compose run --rm simple-evals python scripts/analysis/customgpt_retrieval_forensics.py \
       --run-dir results/run_XXX --analyze
"""

import json
import sys
from pathlib import Path


BATCH_SIZE = 50


def main():
    if len(sys.argv) < 2:
        print("Usage: python fetch_mysql_forensics.py <run_dir>")
        print("  run_dir: Path to benchmark run directory containing forensics_prompt_ids.json")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    ids_path = run_dir / "forensics_prompt_ids.json"

    if not ids_path.exists():
        print(f"Error: {ids_path} not found.")
        print("Run --extract-ids first with customgpt_retrieval_forensics.py")
        sys.exit(1)

    with open(ids_path, "r") as f:
        prompt_ids_data = json.load(f)

    prompt_ids = [v["prompt_id"] for v in prompt_ids_data.values()]
    print(f"Fetching {len(prompt_ids)} prompts from MySQL...")

    # Import MySQL client from response-debugger project
    try:
        from src.mysql_loader import MySQLClient, MySQLConfig
    except ImportError:
        print("Error: Could not import src.mysql_loader")
        print("This script must run inside the customgpt-response-debugger container.")
        print("See docstring for usage instructions.")
        sys.exit(1)

    config = MySQLConfig.from_env()
    mysql_data = {}

    with MySQLClient(config) as client:
        with client.connection.cursor() as cursor:
            for i in range(0, len(prompt_ids), BATCH_SIZE):
                batch = prompt_ids[i : i + BATCH_SIZE]
                placeholders = ", ".join(["%s"] * len(batch))
                query = (
                    "SELECT id, user_query, openai_prompt, openai_response, "
                    "citations, conversation_id "
                    "FROM prompt_histories "
                    f"WHERE id IN ({placeholders}) "
                    "AND deleted_at IS NULL"
                )
                cursor.execute(query, batch)
                rows = cursor.fetchall()

                for row in rows:
                    row_id = str(row["id"])
                    mysql_data[row_id] = {
                        "id": row["id"],
                        "user_query": row.get("user_query", ""),
                        "openai_prompt": row.get("openai_prompt", ""),
                        "openai_response": row.get("openai_response", ""),
                        "citations": (
                            row["citations"]
                            if isinstance(row.get("citations"), str)
                            else json.dumps(row.get("citations"), default=str)
                        ),
                        "conversation_id": row.get("conversation_id"),
                    }

                batch_num = i // BATCH_SIZE + 1
                total_batches = (len(prompt_ids) + BATCH_SIZE - 1) // BATCH_SIZE
                print(f"  Batch {batch_num}/{total_batches}: fetched {len(rows)} rows")

    output_path = run_dir / "forensics_mysql_data.json"
    with open(output_path, "w") as f:
        json.dump(mysql_data, f, indent=2, default=str)

    found = len(mysql_data)
    missing = len(prompt_ids) - found
    print(f"\nSaved {found} records to {output_path}")
    if missing > 0:
        print(f"Warning: {missing} prompt IDs not found in MySQL")
    print(f"\nNext: python scripts/analysis/customgpt_retrieval_forensics.py "
          f"--run-dir {run_dir} --analyze")


if __name__ == "__main__":
    main()
