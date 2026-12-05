"""Unit checks for the rank transform and the batch selection rules.

These are pure functions over a DataFrame, so they can be checked on synthetic
data with known answers rather than inferred from pipeline output. What is
verified:

* the percentile transform puts the *most negative* raw score at rank 1.0,
  since every smina function reports an affinity where lower is better. Getting
  this backwards would silently invert the entire study.
* consensus and disagreement are the mean and SD of those percentiles.
* a compound that every function ranks identically has zero disagreement, and
  one that functions rank at opposite extremes has a large disagreement.
* each rule returns exactly BATCH_SIZE compounds, which is what makes the
  expensive-tier cost equal across rules.
* the scaffold rule never exceeds SCAFFOLD_CAP compounds per scaffold.
* the strict disagreement rule draws only from the top 25% by consensus.

Run:  python -m tests.check_select
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    BATCH_SIZE,
    DISAGREEMENT_PREFILTERS,
    SCAFFOLD_CAP,
    SCORING_FUNCTIONS,
    SELECTION_RULES,
)
from src.select import add_consensus, pick_batches  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        failures.append(message)


def synthetic(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        base = rng.normal(-8, 1.5)
        row = {
            "compound_id": f"C{i:04d}",
            "label": int(i < 60),
            "scaffold": f"S{i % 40}",          # 40 scaffolds, 15 compounds each
            "mw": float(rng.normal(350, 60)),
            "n_rot": int(rng.integers(0, 10)),
            "heavy_atoms": int(rng.integers(15, 40)),
            "clogp": float(rng.normal(3, 1)),
        }
        for j, sf in enumerate(SCORING_FUNCTIONS):
            # scale each function differently on purpose: the rank transform
            # has to be immune to it
            scale = (1.0, 0.7, 3.0, 0.9, 0.8)[j]
            row[sf] = (base + rng.normal(0, 0.4)) * scale
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = synthetic()

    print("rank transform")
    # a controlled frame: known ordering on every function
    ctrl = pd.DataFrame({
        "compound_id": ["best", "mid", "worst"],
        "label": [1, 0, 0],
        "scaffold": ["A", "B", "C"],
        "mw": [300.0, 320.0, 340.0],
        "n_rot": [3, 4, 5],
        "heavy_atoms": [20, 22, 24],
        "clogp": [2.0, 2.5, 3.0],
    })
    for sf in SCORING_FUNCTIONS:
        ctrl[sf] = [-10.0, -7.0, -4.0]
    ctrl = add_consensus(ctrl.copy(), "ctrl")
    best = ctrl.set_index("compound_id").loc["best"]
    worst = ctrl.set_index("compound_id").loc["worst"]
    check(best["consensus"] == 1.0,
          "most negative score maps to percentile 1.0 (best)")
    check(worst["consensus"] == 0.0,
          "least negative score maps to percentile 0.0 (worst)")
    check(np.isclose(best["disagreement"], 0.0),
          "unanimous ranking gives zero disagreement")

    # a compound ranked top by one function and bottom by another
    split = ctrl.copy()
    split.loc[0, SCORING_FUNCTIONS[0]] = -1.0     # 'best' now worst on function 1
    split = add_consensus(split, "split")
    d_split = float(split.set_index("compound_id").loc["best", "disagreement"])
    check(d_split > 0.3,
          f"contradictory functions give large disagreement ({d_split:.2f})")

    print("\nselection rules")
    scored = add_consensus(df.copy(), "synthetic")
    batches = pick_batches(scored, "synthetic")

    rules_found = sorted(batches["rule"].unique())
    check(rules_found == sorted(SELECTION_RULES),
          f"all rules produced a batch: {rules_found}")

    for rule, grp in batches.groupby("rule"):
        check(len(grp) == BATCH_SIZE,
              f"{rule} returned exactly {BATCH_SIZE} compounds (got {len(grp)})")
        check(grp["compound_id"].nunique() == len(grp),
              f"{rule} has no duplicate compounds")

    lookup = scored.set_index("compound_id")

    scaf_ids = batches[batches["rule"] == "consensus_scaffold"]["compound_id"]
    counts = lookup.loc[scaf_ids, "scaffold"].value_counts()
    # The synthetic library holds 40 scaffolds, so a 100-compound batch cannot
    # be filled at a cap of 2 and the rule must relax it. The relaxation has to
    # be minimal: no more than ceil(batch / distinct scaffolds), and never
    # tighter than the nominal cap.
    n_scaffolds = scored["scaffold"].nunique()
    minimum_feasible = max(SCAFFOLD_CAP, -(-BATCH_SIZE // n_scaffolds))
    check(counts.max() <= minimum_feasible,
          f"scaffold cap relaxed no further than necessary "
          f"(max {counts.max()} per scaffold, minimum feasible "
          f"{minimum_feasible}, nominal cap {SCAFFOLD_CAP})")

    plain_ids = batches[batches["rule"] == "consensus"]["compound_id"]
    plain_scaffolds = lookup.loc[plain_ids, "scaffold"].nunique()
    check(len(counts) >= plain_scaffolds,
          f"scaffold rule is at least as diverse as plain consensus "
          f"({len(counts)} vs {plain_scaffolds} scaffolds)")

    top_consensus = set(
        scored.nlargest(int(len(scored) * DISAGREEMENT_PREFILTERS["disagreement_strict"]),
                        "consensus")["compound_id"]
    )
    strict_ids = set(batches[batches["rule"] == "disagreement_strict"]["compound_id"])
    check(strict_ids <= top_consensus,
          "strict disagreement rule draws only from the top 25% by consensus")

    dis = lookup.loc[list(strict_ids), "disagreement"].mean()
    con = lookup.loc[list(plain_ids), "disagreement"].mean()
    check(dis > con,
          f"disagreement batch is more contentious than consensus batch "
          f"({dis:.3f} vs {con:.3f})")

    print(f"\n{len(failures)} failure(s)")
    if failures:
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ALL CHECKS PASS")


if __name__ == "__main__":
    main()
