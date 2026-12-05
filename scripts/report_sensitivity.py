"""Exploratory sensitivity checks for the report, using saved scores only.

Written with OpenAI Codex for this project. All verification is hypothetical
and perfect. No new docking is run. Run: python scripts/report_sensitivity.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "work/farmshare_import_20261205T013403266689Z/results"
OUT = ROOT / "writeup"
sf = ["vina", "vinardo", "ad4_scoring", "dkoes_scoring", "dkoes_fast"]
lib = pd.read_csv(SOURCE / "scored_library.csv")
bat = pd.read_csv(SOURCE / "batches.csv")
selected = bat.merge(lib, on=["target", "compound_id"], validate="many_to_one")
assert not lib.duplicated(["target", "compound_id"]).any()

rows = []
for target, g in lib.groupby("target"):
    ranked = g.sort_values("consensus", ascending=False)
    for threshold in (.90, .95, .98):
        trusted = g[(g[["pct_" + f for f in sf]] >= threshold).all(axis=1)]
        pool = ranked.head(int(len(g) * .25))
        pool = pool[~pool.compound_id.isin(trusted.compound_id)]
        pool = pool.sort_values("disagreement", ascending=False)
        for budget in (25, 50, 100, 150, 200):
            checks = pool.head(budget)
            assert len(checks) == budget
            assert not set(checks.compound_id) & set(trusted.compound_id)
            baseline = g.nlargest(budget, "consensus")
            tp = int(trusted.label.sum() + checks.label.sum())
            baseline_tp = int(baseline.label.sum())
            remaining_consensus = ranked[~ranked.compound_id.isin(trusted.compound_id)].head(budget)
            trust_consensus_tp = int(trusted.label.sum() + remaining_consensus.label.sum())
            rows.append({"target": target, "threshold": threshold,
                         "checks_per_target": budget,
                         "trusted": len(trusted), "trusted_actives": int(trusted.label.sum()),
                         "false_positives": len(trusted) - int(trusted.label.sum()),
                         "policy_actives": tp, "consensus_actives": baseline_tp,
                         "gain": tp - baseline_tp,
                         "trust_then_consensus_actives": trust_consensus_tp,
                         "gain_vs_same_trust_consensus": tp - trust_consensus_tp})
details = pd.DataFrame(rows)
details.to_csv(OUT / "policy_sensitivity_by_target.csv", index=False)
pooled = details.groupby(["threshold", "checks_per_target"], as_index=False)[
    ["trusted", "trusted_actives", "false_positives", "policy_actives", "consensus_actives", "gain",
     "trust_then_consensus_actives", "gain_vs_same_trust_consensus"]].sum()
pooled.to_csv(OUT / "policy_sensitivity.csv", index=False)

combo = []
for target, g in lib.groupby("target"):
    union = selected[(selected.target == target) & selected.rule.isin(
        ["consensus", "disagreement_strict"])].drop_duplicates("compound_id")
    n = len(union)
    baseline = g.nlargest(n, "consensus")
    boundary = float(baseline.consensus.iloc[-1])
    above = g[g.consensus > boundary]
    tied = g[g.consensus == boundary]
    slots = n - len(above)
    active_ties = int(tied.label.sum())
    min_tp = int(above.label.sum()) + max(0, slots - (len(tied) - active_ties))
    max_tp = int(above.label.sum()) + min(slots, active_ties)
    hits = int(union.label.sum())
    combo.append({"target": target, "unique_selections": n,
                  "combined_actives": hits, "consensus_actives": int(baseline.label.sum()),
                  "gain": hits - int(baseline.label.sum()),
                  "boundary_tie_size": len(tied), "tie_slots": slots,
                  "consensus_min_actives_over_boundary_ties": min_tp,
                  "consensus_max_actives_over_boundary_ties": max_tp})
combo = pd.DataFrame(combo)
combo.to_csv(OUT / "combination_by_target.csv", index=False)
gain = int(combo.gain.sum())
leave_one_out = {r.target: gain - int(r.gain) for r in combo.itertuples()}

correlations = []
for target, g in lib.groupby("target"):
    corr = g[["pct_" + f for f in sf]].corr(method="spearman")
    values = [float(corr.iloc[i, j]) for i in range(5) for j in range(i + 1, 5)]
    correlations.append({"target": target, "min_pairwise_rho": min(values),
                         "median_pairwise_rho": float(pd.Series(values).median()),
                         "max_pairwise_rho": max(values)})
summary = {"note": "Exploratory checks on existing six-target data; no independent validation.",
           "policy_grid_comparisons": len(pooled),
           "disagreement_beats_same_trust_consensus_count": int((pooled.gain_vs_same_trust_consensus > 0).sum()),
           "combined_gain": gain, "leave_one_target_out_gain": leave_one_out,
           "combined_gain_min_over_consensus_boundary_ties": int(combo.combined_actives.sum() -
               combo.consensus_max_actives_over_boundary_ties.sum()),
           "combined_gain_max_over_consensus_boundary_ties": int(combo.combined_actives.sum() -
               combo.consensus_min_actives_over_boundary_ties.sum()),
           "scoring_correlations": correlations}
(OUT / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(pooled.to_string(index=False))
print("\nCombination by target:\n" + combo.to_string(index=False))
print("\n" + json.dumps(summary, indent=2))
