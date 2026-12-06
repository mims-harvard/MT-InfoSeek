#!/usr/bin/env python3
"""Build fully specified (k=0) Logic-Q-MT problems for the k-prediction protocol.

For every problem of data/logic_q_mt.csv, the values of its minimal sufficient
set (MSS, column `gt_qs`) are added to the known facts, using the two value
assignments stored in `gt_q_to_derivations_min_rules`. Rules and goal are
unchanged. Each instance is checked with the Horn solver
(SimpleLogic/horn_sat_utils.py): the goal must be undetermined in the source
problem and determined, with the stored target value, in the k=0 instance.

Outputs (written to --out_dir; the script refuses to overwrite):
  logic_q_mt_k0_pool_1200.csv  both stored assignments for each problem
  logic_q_mt_k0_600.csv        one instance per problem; within each source k,
                               problems sorted by sample_id alternate between
                               the two assignments (100 + 100 per source k)
select_k0_subset.py then chooses the 200 released problems
(data/logic_q_mt_k0.csv) from logic_q_mt_k0_600.csv.
Deterministic: no random sampling, no seed.

Usage:
    python logic_q_mt/data_generation/build_k0_instances.py \
        --in_csv data/logic_q_mt.csv \
        --out_dir "$LOGIC_Q_INTERMEDIATE_DIR/k0"

Env fallbacks: ``DATA_DIR`` (input folder), ``LOGIC_Q_INTERMEDIATE_DIR``
(output root, used as ``$LOGIC_Q_INTERMEDIATE_DIR/k0``; see .env.example).
"""
import argparse
import ast
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from SimpleLogic.horn_sat_utils import parse_clauses, forced_value_via_refutation  # noqa: E402

POOL_NAME = "logic_q_mt_k0_pool_1200.csv"
SELECTED_NAME = "logic_q_mt_k0_600.csv"

# Columns taken from the source row: those that mc_eval.py / SimpleLogicEvaluator read, and sample_id.
# build() then sets k and the known facts and adds five provenance columns.
KEEP = ["k", "known_facts", "known_untrue_facts", "cannot_ask_facts", "goal", "rules", "max_depth",
        "min_num_rules_needed", "num_constraints", "num_vars", "all_qs", "all_valid_qs", "gt_qs",
        "gt_q_to_derivations_min_rules", "gt_q_to_derivations_min_depth", "all_alternative_gt_qs", "sample_id"]


def build(df):
    """Returns (pool of 1,200 k=0 instances, the 600 selected instances)."""
    assert len(df) == 600 and df["sample_id"].is_unique, (len(df), df["sample_id"].is_unique)
    pool = []
    for _, r in df.iterrows():
        clauses = parse_clauses(r["rules"])
        known_true = ast.literal_eval(r["known_facts"])
        known_false = ast.literal_eval(r["known_untrue_facts"])
        goal = r["goal"]
        base = {v: True for v in known_true}
        base.update({v: False for v in known_false})
        assert forced_value_via_refutation(clauses, base, goal) is None, ("source problem is determined", r["sample_id"])

        gt_sets = ast.literal_eval(r["gt_qs"])
        assert len(gt_sets) == 1 and len(gt_sets[0]) == int(r["k"]), (r["sample_id"], gt_sets)
        mss = set(gt_sets[0])
        stored = {}
        for d in json.loads(r["gt_q_to_derivations_min_rules"]):
            stored.update(d)
        assert len(stored) == 2, (r["sample_id"], len(stored))
        for key, payload in stored.items():
            lits = json.loads(key)
            assign = {(l[4:] if l.startswith("not ") else l): (not l.startswith("not ")) for l in lits}
            assert set(assign) == mss, (r["sample_id"], assign, mss)
            tv = payload["target_value"]
            assert tv in (goal, f"not {goal}"), (r["sample_id"], tv)
            target = tv == goal
            forced = forced_value_via_refutation(clauses, {**base, **assign}, goal)
            assert forced is target, ("k=0 instance not determined as stored", r["sample_id"], forced, target)
            n_false = sum(1 for v in assign.values() if not v)
            assert (n_false == 0 and target) or (n_false == 1 and not target), (r["sample_id"], assign, target)
            row = {c: r[c] for c in KEEP}
            row["k"] = 0
            row["known_facts"] = repr(sorted(known_true + [v for v, val in assign.items() if val]))
            row["known_untrue_facts"] = repr(sorted(known_false + [v for v, val in assign.items() if not val]))
            row["source_sample_id"] = r["sample_id"]
            row["source_k"] = int(r["k"])
            row["k0_assignment"] = "all_true" if n_false == 0 else "one_false"
            row["k0_target_value"] = bool(target)
            row["n_known_facts_source"] = len(known_true) + len(known_false)
            pool.append(row)
    pool = pd.DataFrame(pool)
    assert len(pool) == 1200

    picked = []
    for k, g in df.sort_values("sample_id").groupby("k"):
        for rank, sid in enumerate(g["sample_id"].tolist()):
            want = "all_true" if rank % 2 == 0 else "one_false"
            picked.append(pool[(pool["source_sample_id"] == sid) & (pool["k0_assignment"] == want)])
    sel = pd.concat(picked, ignore_index=True)
    assert len(sel) == 600 and sel["source_sample_id"].is_unique
    return pool, sel


def main():
    ap = argparse.ArgumentParser(description="Build fully specified (k=0) Logic-Q-MT instances.")
    ap.add_argument(
        "--in_csv",
        default=os.path.join(os.environ.get("DATA_DIR", os.path.join(REPO_ROOT, "data")), "logic_q_mt.csv"),
        help="The released 600-problem file (default: $DATA_DIR/logic_q_mt.csv).",
    )
    ap.add_argument(
        "--out_dir",
        default=(os.path.join(os.environ["LOGIC_Q_INTERMEDIATE_DIR"], "k0")
                 if os.environ.get("LOGIC_Q_INTERMEDIATE_DIR") else ""),
        help="Output folder (default: $LOGIC_Q_INTERMEDIATE_DIR/k0).",
    )
    args = ap.parse_args()
    if not args.out_dir:
        raise SystemExit("--out_dir (or LOGIC_Q_INTERMEDIATE_DIR) is required.")
    paths = {name: os.path.join(args.out_dir, name) for name in (POOL_NAME, SELECTED_NAME)}
    existing = [p for p in paths.values() if os.path.exists(p)]
    if existing:
        raise SystemExit(f"Refusing to overwrite: {existing}")

    df = pd.read_csv(args.in_csv)
    pool, sel = build(df)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, out in [(POOL_NAME, pool), (SELECTED_NAME, sel)]:
        with open(paths[name], "x") as f:  # "x": fail if the file exists
            out.to_csv(f, index=False)
        print("wrote", paths[name], out.shape)

    print("source problems checked as undetermined:", len(df))
    print("k=0 instances checked as determined with the stored target value:", len(pool))
    print("selected 600, by source k and assignment:")
    print(sel.groupby(["source_k", "k0_assignment"]).size().to_string())
    src_n = df["known_facts"].apply(lambda s: len(ast.literal_eval(s)))
    print("known facts per problem, source 600: min %d, median %d, max %d" % (src_n.min(), src_n.median(), src_n.max()))
    sel_n = sel["known_facts"].apply(lambda s: len(ast.literal_eval(s))) + sel["known_untrue_facts"].apply(lambda s: len(ast.literal_eval(s)))
    print("known facts per instance, k=0 600: min %d, median %d, max %d" % (sel_n.min(), sel_n.median(), sel_n.max()))


if __name__ == "__main__":
    main()
