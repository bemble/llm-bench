#!/usr/bin/env python3
"""
Generate the large CSV fixtures used by the `csv-cross-50k` performance test:

    datasets/fixtures/users.csv     user_id,region          (N rows)
    datasets/fixtures/events.csv    event_id,user_id,amount (N rows)
    datasets/fixtures/expected.json {"eu_total": ..., "n_users": N, "n_events": N}

The benchmark asks the model to write code that joins these two files and sums
the amounts for users in region "EU"; the harness records how long that code
takes to run. Seeded, so the data + expected answer are reproducible.

    python3 make_csv_fixtures.py            # 50,000 rows each (default)
    python3 make_csv_fixtures.py --n 200000 # stress a slow solution harder

These files are git-ignored (regenerate locally); they're too big to commit.
"""

import os
import csv
import json
import random
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "datasets", "fixtures")
REGIONS = ["EU", "US", "APAC", "LATAM"]


def main():
    ap = argparse.ArgumentParser(description="Generate large CSV fixtures.")
    ap.add_argument("--n", type=int, default=50000, help="rows per file")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    # users
    region_of = {}
    with open(os.path.join(OUT_DIR, "users.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "region"])
        for uid in range(1, args.n + 1):
            region = rng.choice(REGIONS)
            region_of[uid] = region
            w.writerow([uid, region])

    # events (reference EU total computed as we go)
    eu_total = 0
    with open(os.path.join(OUT_DIR, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "user_id", "amount"])
        for eid in range(1, args.n + 1):
            uid = rng.randint(1, args.n)
            amount = rng.randint(1, 500)
            if region_of[uid] == "EU":
                eu_total += amount
            w.writerow([eid, uid, amount])

    with open(os.path.join(OUT_DIR, "expected.json"), "w") as f:
        json.dump({"eu_total": eu_total, "n_users": args.n, "n_events": args.n}, f)

    print(f"Wrote {OUT_DIR}/ (users.csv, events.csv, expected.json)")
    print(f"  {args.n} rows each | EU total = {eu_total}")


if __name__ == "__main__":
    main()
