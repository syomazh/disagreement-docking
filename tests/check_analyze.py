"""End-to-end check of the analysis stage on synthetic inputs.

The analysis stage is the one place where a bug costs the most: it runs last,
after hours of docking, and a crash there means the figures do not exist when
they are needed. So it is exercised here against synthetic data shaped exactly
like the real pipeline output - same columns, same dtypes, same rule names -
written into a scratch directory, with the module's output paths redirected so
nothing real is overwritten.

Actives are given a genuinely better consensus than decoys so the metrics have
a signal to find; the point is to prove every code path runs and every output
file appears, not to validate the science.

Run:  python -m tests.check_analyze
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import src.analyze as A  # noqa: E402
from src.config import BATCH_SIZE, SCORING_FUNCTIONS, SELECTION_RULES  # noqa: E402
from src.select import add_consensus, pick_batches  # noqa: E402

TARGETS = ["ampc", "cdk2", "aa2ar"]
failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        failures.append(message)


def synthetic_target(target: str, n: int, n_active: int, rng) -> pd.DataFrame:
    rows = []
    for i in range(n):
        is_active = i < n_active
        # actives bind better on average, with overlap so the task is not trivial
        base = rng.normal(-9.5 if is_active else -8.0, 1.2)
        row = {
            "compound_id": f"{target}_{i:04d}",
            "label": int(is_active),
            "smiles": "CCO",
            "scaffold": f"{target}_S{i % 120}",
            "mw": float(rng.normal(360, 70)),
            "clogp": float(rng.normal(3, 1.2)),
            "tpsa": float(rng.normal(75, 25)),
            "n_rot": int(rng.integers(0, 11)),
            "hbd": int(rng.integers(0, 4)),
            "hba": int(rng.integers(1, 8)),
            "heavy_atoms": int(rng.integers(15, 42)),
            "formal_charge": 0,
        }
        for j, sf in enumerate(SCORING_FUNCTIONS):
            scale = (1.0, 0.7, 3.0, 0.9, 0.8)[j]
            row[sf] = (base + rng.normal(0, 0.5)) * scale
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    scratch = Path(tempfile.mkdtemp(prefix="dd_analyze_"))
    results, figures = scratch / "results", scratch / "figures"
    results.mkdir()
    figures.mkdir()
    rng = np.random.default_rng(7)

    scored_all, batches_all = [], []
    for target in TARGETS:
        df = synthetic_target(target, 1200, 60, rng)
        df = add_consensus(df, target)
        scored_all.append(df)
        batches_all.append(pick_batches(df, target))
    scored = pd.concat(scored_all, ignore_index=True)
    batches = pd.concat(batches_all, ignore_index=True)

    # Fake an expensive tier: correlated with consensus but not identical, so
    # the overturn statistics have something non-degenerate to measure.
    key = scored.set_index(["target", "compound_id"])
    gbsa_rows = []
    for _, r in batches.drop_duplicates(["target", "compound_id"]).iterrows():
        cons = float(key.loc[(r["target"], r["compound_id"]), "consensus"])
        gbsa_rows.append({
            "target": r["target"], "compound_id": r["compound_id"],
            "ok": True, "error": "",
            "dg_gbsa": round(-20 * cons + rng.normal(0, 4), 3),
            "e_complex_kj": 0.0, "e_ligand_kj": 0.0, "e_pocket_kj": 0.0,
            "relax_kj": 0.0, "min_rmsd_ang": 0.4, "n_ligand_atoms": 40,
            "seconds": float(rng.normal(35, 5)),
        })
    gbsa = pd.DataFrame(gbsa_rows)

    scored.to_csv(results / "scored_library.csv", index=False)
    batches.to_csv(results / "batches.csv", index=False)
    gbsa.to_csv(results / "mmgbsa.csv", index=False)
    (results / "docking_cost.json").write_text(json.dumps(
        [{"target": t, "core_seconds": 52000.0} for t in TARGETS]))
    (results / "rescore_cost.json").write_text(json.dumps(
        [{"target": t, "core_seconds": 900.0} for t in TARGETS]))

    A.RESULTS, A.FIGURES = results, figures
    print("running analyze.main() on synthetic data\n")
    A.main()

    print("\noutputs")
    for name in ("metrics_by_rule.csv", "metrics_pooled.csv", "significance.csv",
                 "confounders.csv", "overturn.csv"):
        check((results / name).exists(), f"{name} written")
    for name in ("fig1_actives_and_diversity.png",
                 "fig2_consensus_vs_disagreement.png",
                 "fig3_property_control.png",
                 "fig4_scoring_functions.png",
                 "fig5_gbsa_vs_consensus.png"):
        p = figures / name
        check(p.exists() and p.stat().st_size > 5000,
              f"{name} rendered ({p.stat().st_size // 1024 if p.exists() else 0} KB)")

    metrics = pd.read_csv(results / "metrics_by_rule.csv")
    check(len(metrics) == len(TARGETS) * len(SELECTION_RULES),
          f"metrics cover every target x rule ({len(metrics)} rows)")
    check(bool((metrics["n"] == BATCH_SIZE).all()),
          "every batch has the configured size")
    check(bool(metrics["actives_per_core_h"].notna().all()),
          "actives per core-hour computed for every rule")
    rnd = metrics[metrics["rule"] == "random"]
    oth = metrics[metrics["rule"] == "consensus"]
    check(bool((rnd["total_core_h_standalone"].to_numpy()
                < oth["total_core_h_standalone"].to_numpy()).all()),
          "random is costed without the shared docking bill")

    # ...but it is NOT free: MM-GBSA minimises a docked pose, so a random batch
    # still pays to dock its own members. Costing it at GBSA alone overstated
    # its actives-per-core-hour by ~16x.
    gbsa_only = rnd["expensive_core_h"].to_numpy()
    check(bool((rnd["total_core_h_standalone"].to_numpy() > gbsa_only).all()),
          "random still pays to dock its own batch members")
    implied = (rnd["total_core_h_standalone"].to_numpy() - gbsa_only) * 3600
    expected = (rnd["n"].to_numpy() * rnd["dock_core_s_per_compound"].to_numpy())
    check(bool(np.allclose(implied, expected, rtol=1e-6)),
          "random's docking charge equals n x per-compound docking cost")

    print(f"\n{len(failures)} failure(s)")
    shutil.rmtree(scratch, ignore_errors=True)
    if failures:
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ALL CHECKS PASS")


if __name__ == "__main__":
    main()
