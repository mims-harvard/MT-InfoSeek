#!/usr/bin/env python3
"""Choose the 200 released fully specified (k=0) Logic-Q-MT problems.

A stem is the pair (rules, goal). The 600 problems of data/logic_q_mt.csv have
462 distinct stems: 410 stems carry one problem and 52 stems carry 2 to 10
problems that differ only in the known facts. logic_q_mt_k0_600.csv (written by
build_k0_instances.py) has one k=0 problem per source problem, so it inherits
this structure. This script keeps at most one k=0 problem per stem and chooses
200 of them, the number of problems of every k in data/logic_q_mt.csv.

Rule (deterministic, no random sampling, no seed):
  1. Order the 600 k=0 rows by source_sample_id and keep the first row of each stem.
  2. Within each cell (source_k, k0_assignment) take an evenly spaced sample of
     the quota below from the rows kept in step 1: position (i * n) // q for
     i = 0..q-1, where n is the cell size and q the quota.
  Quotas: all_true 34/33/33 and one_false 33/34/33 for source_k 1/2/3
  (100 + 100 = 200; 67, 67 and 66 per source_k).

The output reproduces data/logic_q_mt_k0.csv byte for byte; the script refuses
to overwrite an existing file, so write it elsewhere and compare:

    python logic_q_mt/data_generation/select_k0_subset.py \
        --in_csv "$LOGIC_Q_INTERMEDIATE_DIR/k0/logic_q_mt_k0_600.csv" \
        --out_csv "$LOGIC_Q_INTERMEDIATE_DIR/k0/logic_q_mt_k0.csv"
    cmp "$LOGIC_Q_INTERMEDIATE_DIR/k0/logic_q_mt_k0.csv" data/logic_q_mt_k0.csv

Env fallback: ``LOGIC_Q_INTERMEDIATE_DIR`` (both paths default to
``$LOGIC_Q_INTERMEDIATE_DIR/k0/``; see .env.example).
"""
import argparse
import os

import pandas as pd

QUOTA = {
    ("1", "all_true"): 34, ("2", "all_true"): 33, ("3", "all_true"): 33,
    ("1", "one_false"): 33, ("2", "one_false"): 34, ("3", "one_false"): 33,
}


def select(df):
    """Returns the 200 chosen rows of the 600-row k=0 file (all cells read as strings)."""
    assert len(df) == 600 and (df["k"] == "0").all()
    df = df.copy()
    df["_sid"] = df["source_sample_id"].astype(int)
    df = df.sort_values("_sid").reset_index(drop=True)
    stem = df["rules"] + "\x1f" + df["goal"]
    first = df[~stem.duplicated(keep="first")]
    print(f"distinct stems: {len(first)} of {len(df)} rows")
    picked = []
    for (source_k, assignment), q in QUOTA.items():
        cell = first[(first["source_k"] == source_k) & (first["k0_assignment"] == assignment)]
        n = len(cell)
        assert n >= q, (source_k, assignment, n, q)
        pos = [(i * n) // q for i in range(q)]
        assert len(set(pos)) == q
        picked.append(cell.iloc[pos])
        print(f"source_k {source_k}, {assignment}: {q} of {n} rows with distinct stems")
    sub = pd.concat(picked).sort_values("_sid")
    assert len(sub) == 200
    sub_stem = sub["rules"] + "\x1f" + sub["goal"]
    assert sub_stem.nunique() == 200
    return sub.drop(columns=["_sid"])


def main():
    k0_dir = (os.path.join(os.environ["LOGIC_Q_INTERMEDIATE_DIR"], "k0")
              if os.environ.get("LOGIC_Q_INTERMEDIATE_DIR") else "")
    ap = argparse.ArgumentParser(description="Choose the 200 released k=0 Logic-Q-MT problems.")
    ap.add_argument(
        "--in_csv",
        default=os.path.join(k0_dir, "logic_q_mt_k0_600.csv") if k0_dir else "",
        help="logic_q_mt_k0_600.csv from build_k0_instances.py.",
    )
    ap.add_argument(
        "--out_csv",
        default=os.path.join(k0_dir, "logic_q_mt_k0.csv") if k0_dir else "",
        help="Output CSV (opened in mode 'x').",
    )
    args = ap.parse_args()
    if not args.in_csv or not args.out_csv:
        raise SystemExit("--in_csv and --out_csv (or LOGIC_Q_INTERMEDIATE_DIR) are required.")

    # dtype=str and keep_default_na=False keep every cell exactly as written in the input file.
    df = pd.read_csv(args.in_csv, dtype=str, keep_default_na=False)
    sub = select(df)
    with open(args.out_csv, "x") as f:  # "x": fail if the file exists
        sub.to_csv(f, index=False)
    back = pd.read_csv(args.out_csv, dtype=str, keep_default_na=False)
    assert back.equals(sub.reset_index(drop=True))
    print(f"wrote {args.out_csv}: {len(sub)} rows, {(sub['rules'] + chr(31) + sub['goal']).nunique()} distinct stems")
    print(sub.groupby(["source_k", "k0_assignment"]).size().to_string())


if __name__ == "__main__":
    main()
