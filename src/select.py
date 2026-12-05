"""Stage 4: turn five raw score columns into consensus/disagreement and pick batches.

Scale problem
-------------
vina and vinardo are calibrated in kcal/mol; ad4_scoring is on the AutoDock4
scale; the dkoes_* functions are unitless regression outputs. Averaging them
directly, or taking their variance, would mostly measure the fact that they use
different units. Every function is therefore converted to a *within-target
percentile rank* first (0 = worst compound in this library, 1 = best). After
that transform:

    consensus     = mean percentile rank across the five functions
    disagreement  = standard deviation of those percentile ranks

Both are unitless, bounded, and comparable across targets.

Selection rules (all produce exactly BATCH_SIZE compounds, so every batch costs
the same at the expensive tier):

  random              uniform sample of the library - the do-nothing baseline
  consensus           top-N by mean rank - what a normal consensus screen does
  consensus_scaffold  top-N by mean rank, capped per Bemis-Murcko scaffold
  disagreement        among the top CONSENSUS_PREFILTER by consensus, the
                      top-N by disagreement - the hypothesis under test

Run:  python -m src.select
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    BATCH_SIZE,
    DISAGREEMENT_PREFILTERS,
    RESULTS,
    SCAFFOLD_CAP,
    SCORING_FUNCTIONS,
    SEED,
    TARGETS,
    WORK,
)
from src.utils import spearman_rho  # noqa: E402


def load_target(target: str) -> pd.DataFrame | None:
    wdir = WORK / target
    lib_path, score_path = wdir / "library.csv", wdir / "scores.csv"
    if not (lib_path.exists() and score_path.exists()):
        print(f"[{target}] missing library or scores, skipping")
        return None
    lib = pd.read_csv(lib_path)
    scores = pd.read_csv(score_path)
    df = lib.merge(scores, on="compound_id", how="inner")
    for sf in SCORING_FUNCTIONS:
        df[sf] = pd.to_numeric(df[sf], errors="coerce")
    before = len(df)
    df = df.dropna(subset=SCORING_FUNCTIONS).reset_index(drop=True)
    if before != len(df):
        print(f"  dropped {before - len(df)} compounds missing at least one score")
    return df


def add_consensus(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """All smina functions report affinity-like values where lower is better.

    We verify that empirically instead of trusting it: every function should
    correlate positively with vina across a 1000+ compound library. A negative
    correlation would mean the sign convention differs and the rank transform
    needs flipping for that function.
    """
    ref = df[SCORING_FUNCTIONS[0]].to_numpy()
    for sf in SCORING_FUNCTIONS:
        rho = spearman_rho(ref, df[sf].to_numpy())
        flag = "  <-- SIGN CHECK" if rho < 0 else ""
        print(f"    rho(vina, {sf:<14}) = {rho:+.3f}{flag}")

    # percentile rank with 1.0 = most favourable (most negative raw score)
    for sf in SCORING_FUNCTIONS:
        r = rankdata(-df[sf].to_numpy(), method="average")
        df[f"pct_{sf}"] = (r - 1) / (len(r) - 1)

    pct = df[[f"pct_{sf}" for sf in SCORING_FUNCTIONS]].to_numpy()
    df["consensus"] = pct.mean(axis=1)
    df["disagreement"] = pct.std(axis=1, ddof=1)
    df["target"] = target
    return df


def pick_batches(df: pd.DataFrame, target: str) -> pd.DataFrame:
    n = min(BATCH_SIZE, len(df))
    rng = np.random.default_rng(SEED + zlib.crc32(target.encode()) % 10_000)
    picks: dict[str, list[str]] = {}

    picks["random"] = list(df["compound_id"].iloc[
        rng.choice(len(df), size=n, replace=False)
    ])

    by_consensus = df.sort_values("consensus", ascending=False)
    picks["consensus"] = list(by_consensus["compound_id"].head(n))

    # Scaffold-capped consensus. If the library does not hold enough distinct
    # scaffolds to fill the batch at the nominal cap, the cap is relaxed one
    # step at a time rather than returning a short batch: every rule must
    # deliver exactly n compounds or the "identical compute cost" premise of
    # the comparison fails. The effective cap actually used is reported.
    scaffold_keys = {
        row["compound_id"]: (row["scaffold"]
                             if isinstance(row["scaffold"], str) and row["scaffold"]
                             else f"__singleton_{row['compound_id']}")
        for _, row in by_consensus.iterrows()
    }
    chosen: list[str] = []
    chosen_set: set[str] = set()
    counts: dict[str, int] = {}
    effective_cap = SCAFFOLD_CAP
    while len(chosen) < n:
        for cid in by_consensus["compound_id"]:
            if len(chosen) == n:
                break
            if cid in chosen_set:
                continue
            key = scaffold_keys[cid]
            if counts.get(key, 0) >= effective_cap:
                continue
            counts[key] = counts.get(key, 0) + 1
            chosen.append(cid)
            chosen_set.add(cid)
        if len(chosen) < n:
            effective_cap += 1
            if effective_cap > n:       # cannot happen with a full library
                break
    if effective_cap != SCAFFOLD_CAP:
        print(f"    scaffold cap relaxed {SCAFFOLD_CAP} -> {effective_cap} "
              f"to fill the {n}-compound batch")
    picks["consensus_scaffold"] = chosen

    for rule, prefilter in DISAGREEMENT_PREFILTERS.items():
        cutoff = max(n, int(len(df) * prefilter))
        pool = by_consensus.head(cutoff)
        picks[rule] = list(
            pool.sort_values("disagreement", ascending=False)["compound_id"].head(n)
        )

    rows = []
    for rule, ids in picks.items():
        if len(ids) != n:
            raise RuntimeError(
                f"{target}/{rule} produced {len(ids)} compounds, expected {n}; "
                "batches must be equal size for the cost comparison to hold"
            )
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{target}/{rule} contains duplicate compounds")
        for cid in ids:
            rows.append({"target": target, "rule": rule, "compound_id": cid})
    return pd.DataFrame(rows)


def main() -> None:
    all_scored, all_batches, summary = [], [], []
    for target in TARGETS:
        df = load_target(target)
        if df is None:
            continue
        print(f"[{target}] {len(df)} compounds, {int(df['label'].sum())} actives")
        df = add_consensus(df, target)
        batches = pick_batches(df, target)
        all_scored.append(df)
        all_batches.append(batches)

        lookup = df.set_index("compound_id")
        for rule, grp in batches.groupby("rule"):
            sub = lookup.loc[grp["compound_id"]]
            summary.append({
                "target": target,
                "rule": rule,
                "n": len(sub),
                "actives": int(sub["label"].sum()),
                "hit_rate": round(float(sub["label"].mean()), 4),
                "scaffolds": int(sub["scaffold"].nunique()),
                "mean_mw": round(float(sub["mw"].mean()), 1),
                "mean_nrot": round(float(sub["n_rot"].mean()), 2),
                "mean_consensus": round(float(sub["consensus"].mean()), 4),
                "mean_disagreement": round(float(sub["disagreement"].mean()), 4),
            })

    if not all_scored:
        print("nothing to do")
        return

    scored = pd.concat(all_scored, ignore_index=True)
    batches = pd.concat(all_batches, ignore_index=True)
    scored.to_csv(RESULTS / "scored_library.csv", index=False)
    batches.to_csv(RESULTS / "batches.csv", index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(RESULTS / "batch_summary.csv", index=False)
    print("\n" + summary_df.to_string(index=False))
    (RESULTS / "selection_params.json").write_text(json.dumps({
        "batch_size": BATCH_SIZE,
        "scaffold_cap": SCAFFOLD_CAP,
        "disagreement_prefilters": DISAGREEMENT_PREFILTERS,
        "scoring_functions": SCORING_FUNCTIONS,
        "seed": SEED,
    }, indent=2))


if __name__ == "__main__":
    main()
