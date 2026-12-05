"""Reproduce exploratory report checks using saved six-target scores.

Written with OpenAI Codex for this project. The policy comparison below is a
hypothetical perfect-verifier calculation, not a docking or MM-GBSA experiment.
Run from the repository root: python scripts/report_story_checks.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/farmshare_import_20261205T013403266689Z/results"
lib = pd.read_csv(RESULTS / "scored_library.csv")
batches = pd.read_csv(RESULTS / "batches.csv")
sf = ["vina", "vinardo", "ad4_scoring", "dkoes_scoring", "dkoes_fast"]
pct = ["pct_" + name for name in sf]
groups = list(lib.groupby("target"))
baseline = sum(int(g.nlargest(100, "consensus").label.sum()) for _, g in groups)
out = {"targets": [t for t, _ in groups], "n_compounds": len(lib),
       "n_actives": int(lib.label.sum()), "perfect_verifier_consensus": {
           "evaluations": 600, "true_positives": baseline, "false_positives": 0},
       "trust_then_verify": [], "chemistry": [], "combined_rules": []}

for threshold in (0.90, 0.95, 0.98):
    for rule, fraction in (("disagreement", .5), ("strict_disagreement", .25),
                           ("consensus", None)):
        accepted_n = accepted_tp = verified_tp = evaluations = 0
        for target, g in groups:
            trusted = g[(g[pct] >= threshold).all(axis=1)]
            ordered = g.sort_values("consensus", ascending=False)
            pool = ordered if fraction is None else ordered.head(int(len(g) * fraction))
            pool = pool[~pool.compound_id.isin(trusted.compound_id)]
            if fraction is not None:
                pool = pool.sort_values("disagreement", ascending=False)
            checked = pool.head(100)
            assert len(checked) == 100
            assert not set(checked.compound_id) & set(trusted.compound_id)
            accepted_n += len(trusted)
            accepted_tp += int(trusted.label.sum())
            verified_tp += int(checked.label.sum())
            evaluations += len(checked)
        out["trust_then_verify"].append({
            "threshold": threshold, "verification_rule": rule,
            "accepted_without_verification": accepted_n,
            "accepted_true_positives": accepted_tp,
            "verified_true_positives": verified_tp,
            "total_true_positives": accepted_tp + verified_tp,
            "false_positives": accepted_n - accepted_tp,
            "evaluations": evaluations})

selected = batches.merge(lib, on=["target", "compound_id"], validate="many_to_one")
top = pd.concat([g.nlargest(100, "consensus") for _, g in groups])
deep = pd.concat([g.nlargest(200, "consensus").iloc[100:] for _, g in groups])
for name, subset in (("consensus", top), ("consensus_101_200", deep),
                     ("disagreement", selected[selected.rule == "disagreement"]),
                     ("disagreement_strict", selected[selected.rule == "disagreement_strict"])):
    new_scaffolds = new_actives = overlap = 0
    for target, g in subset.groupby("target"):
        base = top[top.target == target]
        ids = set(base.compound_id)
        overlap += len(ids & set(g.compound_id))
        new_actives += int(g[~g.compound_id.isin(ids)].label.sum())
        new_scaffolds += len(set(g[g.label == 1].scaffold.dropna()) -
                            set(base[base.label == 1].scaffold.dropna()))
    out["chemistry"].append({"rule": name, "actives": int(subset.label.sum()),
        "mean_mw": round(float(subset.mw.mean()), 1),
        "mean_clogp": round(float(subset.clogp.mean()), 2),
        "overlap_with_consensus": overlap, "new_actives": new_actives,
        "new_active_scaffolds": new_scaffolds})

for rule in ("disagreement", "disagreement_strict"):
    counts = []; hits = matched_hits = 0
    for target, g in groups:
        union = selected[(selected.target == target) &
                         selected.rule.isin(["consensus", rule])].drop_duplicates("compound_id")
        counts.append({"target": target, "unique_selections": len(union)})
        hits += int(union.label.sum())
        matched_hits += int(g.nlargest(len(union), "consensus").label.sum())
    out["combined_rules"].append({"added_rule": rule, "per_target_budget": counts,
        "unique_selections": sum(r["unique_selections"] for r in counts),
        "combined_actives": hits, "consensus_same_budget_actives": matched_hits})

print(json.dumps(out, indent=2))

if "--figures" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    dest = ROOT / "writeup/figures"
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    strict = [r for r in out["trust_then_verify"]
              if r["verification_rule"] == "strict_disagreement"]
    cons = [r for r in out["trust_then_verify"]
            if r["verification_rule"] == "consensus"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for shift, rows, color, label in ((-.18, strict, "#c15b43", "Trust + verify disagreement"),
                                     (.18, cons, "#315c87", "Trust + verify remaining consensus")):
        bars = axes[0].bar(x + shift, [r["total_true_positives"] for r in rows],
                           width=.35, color=color, label=label)
        axes[0].bar_label(bars, padding=3)
    axes[0].axhline(baseline, color="#555555", linestyle="--", label="Verify consensus only: 178")
    axes[0].set_ylim(0, 245)
    axes[0].set_ylabel("Known actives accepted")
    axes[0].legend(fontsize=8, loc="upper right")
    bars = axes[1].bar(x, [r["false_positives"] for r in strict], color="#c15b43", width=.55)
    axes[1].bar_label(bars, padding=3)
    axes[1].set_ylim(0, 90)
    axes[1].set_ylabel("Decoys accepted without verification")
    axes[1].set_title("Same false positives for both trust policies", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, ["Top 10%", "Top 5%", "Top 2%"])
        ax.set_xlabel("Required rank under every scoring function")
    fig.suptitle("Hypothetical perfect verification: 600 checks for every policy")
    fig.savefig(dest / "fig_trust_policy.png", dpi=200)
    plt.close(fig)

    chem = out["chemistry"]
    labels = ["Consensus\n1-100", "Consensus\n101-200", "Broad\ndisagreement", "Strict\ndisagreement"]
    colors = ["#315c87", "#7895b2", "#c15b43", "#d39a73"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, key, title, fmt in zip(axes, ["mean_mw", "mean_clogp", "new_active_scaffolds"],
                                  ["Mean molecular weight (Da)", "Mean clogP", "New active scaffolds*"],
                                  ["%.1f", "%.2f", "%.0f"]):
        vals = [r[key] for r in chem]
        bars = ax.bar(range(4), vals, color=colors)
        ax.bar_label(bars, fmt=fmt, padding=3)
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("Different selections, but similar chemistry to deeper consensus")
    fig.supxlabel("600 selections per rule; *absent from active consensus top-100 scaffolds, counted within targets", fontsize=9)
    fig.savefig(dest / "fig_chemistry_followup.png", dpi=200)
    plt.close(fig)
