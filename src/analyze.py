"""Stage 6: metrics, statistics and figures.

Answers the three questions the project set out to ask:

  1. Does a disagreement-weighted batch recover more actives per CPU-hour than
     consensus or random selection, at identical expensive-tier cost?
  2. Does it recover more *distinct chemotypes*?
  3. How often does the expensive tier overturn the cheap tier's ranking?

and one question the proposal did not ask but a reviewer certainly will:

  4. Is "disagreement" just a proxy for molecular size? High-variance compounds
     could simply be the big floppy ones, in which case the result is a
     property filter wearing a consensus-scoring costume.

Cost model
----------
The cheap tier (docking + rescoring the whole library) is paid once and is
shared by every rule that uses a score. The expensive tier is charged per rule
at the *full* batch cost, mean seconds per pose times BATCH_SIZE, because in a
real campaign you would run one rule, not four. Random selection is reported
twice: once charged the shared cheap tier (the like-for-like comparison) and
once with only its own batch's docking, since a random batch avoids docking
the rest of the library and does not need five-function rescoring.

Run:  python -m src.analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    BATCH_SIZE,
    FIGURES,
    RESULTS,
    SCORING_FUNCTIONS,
    SELECTION_RULES,
)
from src.utils import spearman_rho  # noqa: E402

# Validated categorical palette (slots 1-4, light surface). Scatter plots use at
# most the first three slots, which are the ones that clear the all-pairs gate.
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
C_YELLOW, C_MAGENTA = "#eda100", "#e87ba4"
RULE_COLORS = {
    "random": C_BLUE,
    "consensus": C_ORANGE,
    "consensus_scaffold": C_AQUA,
    "disagreement": C_YELLOW,
    "disagreement_strict": C_MAGENTA,
}
RULE_LABELS = {
    "random": "Random",
    "consensus": "Consensus",
    "consensus_scaffold": "Consensus\n+ scaffold cap",
    "disagreement": "Disagreement\n(top 50%)",
    "disagreement_strict": "Disagreement\n(top 25%)",
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def flat_label(rule: str) -> str:
    """RULE_LABELS wraps onto two lines for axis ticks; legends want one."""
    return " ".join(RULE_LABELS.get(rule, rule).split())


def style_axes(ax, ylabel: str = "", title: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color="#52514e", fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=8)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load() -> dict:
    scored = pd.read_csv(RESULTS / "scored_library.csv")
    batches = pd.read_csv(RESULTS / "batches.csv")
    data = {"scored": scored, "batches": batches}

    gbsa_path = RESULTS / "mmgbsa.csv"
    data["gbsa"] = pd.read_csv(gbsa_path) if gbsa_path.exists() else None
    if data["gbsa"] is not None:
        # Failed attempts can be retried and appended. Prefer a successful
        # evaluation, then the latest attempt, rather than counting a pose twice.
        gbsa = data["gbsa"].copy()
        gbsa["ok"] = gbsa["ok"].astype(str).str.strip().str.lower().isin(["true", "1"])
        gbsa["ok"] &= np.isfinite(pd.to_numeric(gbsa["dg_gbsa"], errors="coerce"))
        data["gbsa"] = (gbsa.sort_values("ok", kind="stable")
                        .drop_duplicates(["target", "compound_id"], keep="last"))

    costs = {}
    cost_machines = {}
    selected_targets = set(scored["target"])
    for name in ("docking_cost", "rescore_cost"):
        p = RESULTS / f"{name}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        # A ledger must hold exactly one record per target. Duplicates arise when a
        # stage is re-run, or when a cost reconstruction is filed alongside the value
        # the stage measured. Silently taking the last one has already produced a
        # 3.8x wrong cdk2 cost once, so refuse to guess: cost is a headline metric.
        seen = {}
        for r in rows:
            seen.setdefault(r["target"], []).append(r["core_seconds"])
        dupes = {t: v for t, v in seen.items() if len(v) > 1}
        if dupes:
            raise SystemExit(
                f"{p} holds {sum(len(v) for v in dupes.values())} records for "
                f"{len(dupes)} target(s) but must hold one each: "
                + "; ".join(f"{t} = {v} core-s" for t, v in dupes.items())
                + ". Keep the correct record (see scripts/reconstruct_cost.py for how "
                  "a sleep-contaminated measurement is recognised and replaced), move "
                  "the rest to a *_raw.json, and re-run."
            )
        for r in rows:
            if r["target"] not in selected_targets:
                continue
            value = r.get("core_seconds")
            costs.setdefault(r["target"], {})[name] = float(value) if value is not None else float("nan")
            cost_machines.setdefault(r["target"], set()).add(r.get("machine", "legacy_unrecorded"))
    data["costs"] = costs
    data["cost_machines"] = cost_machines
    return data


# ---------------------------------------------------------------------------
# Core table
# ---------------------------------------------------------------------------
def build_metrics(data: dict) -> pd.DataFrame:
    scored, batches, gbsa, costs = (
        data["scored"], data["batches"], data["gbsa"], data["costs"]
    )
    lookup = scored.set_index(["target", "compound_id"])

    gbsa_seconds = {}
    if gbsa is not None and len(gbsa):
        ok = gbsa[gbsa["ok"] == True]  # noqa: E712
        if len(ok):
            gbsa_seconds = ok.groupby("target")["seconds"].mean().to_dict()

    lib_sizes = scored.groupby("target").size().to_dict()

    rows = []
    for (target, rule), grp in batches.groupby(["target", "rule"]):
        idx = [(target, c) for c in grp["compound_id"]]
        sub = lookup.loc[lookup.index.intersection(idx)]
        n, k = len(sub), int(sub["label"].sum())
        lo, hi = wilson(k, n)

        dock_s = costs.get(target, {}).get("docking_cost", float("nan"))
        resc_s = costs.get(target, {}).get("rescore_cost", float("nan"))
        cheap_s = dock_s + resc_s
        exp_s = gbsa_seconds.get(target, float("nan")) * n
        machines = data.get("cost_machines", {}).get(target, {"legacy_unrecorded"})
        # Preserve success/failure coverage independently of selection hits.
        batch_gbsa = (gbsa[(gbsa["target"] == target) & gbsa["compound_id"].isin(grp["compound_id"])]
                      if gbsa is not None else pd.DataFrame())
        n_ok = int(batch_gbsa.loc[batch_gbsa["ok"] == True, "compound_id"].nunique()) if len(batch_gbsa) else 0
        n_attempted = int(batch_gbsa["compound_id"].nunique()) if len(batch_gbsa) else 0

        total_with_cheap = cheap_s + exp_s
        # A random batch skips docking the *rest* of the library, but it cannot
        # skip docking its own members: MM-GBSA minimises a pose that docking
        # produced (see mmgbsa.py, which reads poses_top.sdf). So charge random
        # the per-compound docking cost for its n compounds, plus their GBSA.
        # It still pays no rescoring, since it never forms a consensus.
        n_lib = int(lib_sizes.get(target, 0))
        dock_per_cpd = dock_s / n_lib if n_lib else float("nan")
        random_total = n * dock_per_cpd + exp_s
        total = random_total if rule == "random" else total_with_cheap

        rows.append({
            "target": target,
            "rule": rule,
            "cost_machine": ";".join(sorted(machines)),
            "gbsa_succeeded": n_ok,
            "gbsa_failed": n_attempted - n_ok,
            "gbsa_missing": n - n_attempted,
            "n": n,
            "actives": k,
            "hit_rate": k / n if n else 0.0,
            "hit_lo": lo,
            "hit_hi": hi,
            "scaffolds": int(sub["scaffold"].nunique()),
            "active_scaffolds": int(sub.loc[sub["label"] == 1, "scaffold"].nunique()),
            "mean_mw": float(sub["mw"].mean()),
            "mean_nrot": float(sub["n_rot"].mean()),
            "mean_consensus": float(sub["consensus"].mean()),
            "mean_disagreement": float(sub["disagreement"].mean()),
            "dock_core_s_per_compound": dock_per_cpd,
            "cheap_core_h": cheap_s / 3600,
            "expensive_core_h": exp_s / 3600,
            "total_core_h_shared": total_with_cheap / 3600,
            "total_core_h_standalone": total / 3600,
            "actives_per_core_h": k / (total / 3600) if total and total == total else float("nan"),
        })
    df = pd.DataFrame(rows)
    df["rule"] = pd.Categorical(df["rule"], SELECTION_RULES, ordered=True)
    return df.sort_values(["target", "rule"])


def pooled(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rule, grp in metrics.groupby("rule", observed=True):
        n, k = int(grp["n"].sum()), int(grp["actives"].sum())
        lo, hi = wilson(k, n)
        machines = set(grp["cost_machine"]) if "cost_machine" in grp else {"legacy_unrecorded"}
        comparable = len(machines) == 1 and all(";" not in m for m in machines)
        total = float(grp["total_core_h_standalone"].sum(min_count=len(grp))) if comparable else float("nan")
        rows.append({
            "rule": rule, "n": n, "actives": k, "hit_rate": k / n if n else 0,
            "hit_lo": lo, "hit_hi": hi,
            "scaffolds": int(grp["scaffolds"].sum()),
            "active_scaffolds": int(grp["active_scaffolds"].sum()),
            "total_core_h": total,
            "actives_per_core_h": k / total if total > 0 else float("nan"),
            "costs_comparable": comparable,
        })
    return pd.DataFrame(rows)


def significance(metrics: pd.DataFrame) -> list[dict]:
    """Fisher exact tests of each rule against random, pooled over targets."""
    agg = metrics.groupby("rule", observed=True)[["n", "actives"]].sum()
    if "random" not in agg.index:
        return []
    base_n, base_k = int(agg.loc["random", "n"]), int(agg.loc["random", "actives"])
    out = []
    for rule in agg.index:
        if rule == "random":
            continue
        n, k = int(agg.loc[rule, "n"]), int(agg.loc[rule, "actives"])
        table = [[k, n - k], [base_k, base_n - base_k]]
        odds, p = stats.fisher_exact(table, alternative="greater")
        out.append({
            "rule": str(rule), "actives": k, "n": n,
            "vs_random_odds_ratio": round(float(odds), 3),
            "vs_random_p_one_sided": float(p),
        })
    # the comparison the project actually hinges on
    if {"disagreement", "consensus"} <= set(agg.index):
        a = agg.loc["disagreement"]
        b = agg.loc["consensus"]
        odds, p = stats.fisher_exact(
            [[int(a["actives"]), int(a["n"] - a["actives"])],
             [int(b["actives"]), int(b["n"] - b["actives"])]]
        )
        out.append({
            "rule": "disagreement_vs_consensus",
            "actives": int(a["actives"]), "n": int(a["n"]),
            "vs_random_odds_ratio": round(float(odds), 3),
            "vs_random_p_one_sided": float(p),
        })
    return out


# ---------------------------------------------------------------------------
# Confounder analysis
# ---------------------------------------------------------------------------
def confounders(data: dict) -> pd.DataFrame:
    scored = data["scored"]
    rows = []
    for target, grp in scored.groupby("target"):
        for prop in ("mw", "n_rot", "heavy_atoms", "clogp"):
            rho_dis = spearman_rho(grp[prop], grp["disagreement"])
            rho_con = spearman_rho(grp[prop], grp["consensus"])
            rows.append({
                "target": target, "property": prop,
                "rho_vs_disagreement": round(float(rho_dis), 3),
                "rho_vs_consensus": round(float(rho_con), 3),
            })
        # Can disagreement alone separate actives from decoys?
        for metric in ("consensus", "disagreement"):
            auc = roc_auc(grp["label"].to_numpy(), grp[metric].to_numpy())
            rows.append({
                "target": target, "property": f"AUC({metric})",
                "rho_vs_disagreement": round(auc, 3) if metric == "disagreement" else np.nan,
                "rho_vs_consensus": round(auc, 3) if metric == "consensus" else np.nan,
            })
    return pd.DataFrame(rows)


def dissent(data: dict) -> pd.DataFrame:
    """Which scoring function is the odd one out on contentious compounds?

    Disagreement is only an interesting signal if it reflects genuine
    uncertainty about binding. If instead one function is simply misbehaving -
    for example mis-scoring charged or unusually large ligands - then the
    high-disagreement set is that function's failure mode, not a hard-to-call
    chemistry set. Among the most contentious quartile, this reports how often
    each function is the most optimistic and the most pessimistic of the five.
    A roughly even spread means the disagreement is distributed; one function
    dominating both columns means the signal is really about that function.
    """
    scored = data["scored"]
    pct_cols = [f"pct_{sf}" for sf in SCORING_FUNCTIONS]
    names = np.array(SCORING_FUNCTIONS)
    rows = []
    for target, g in scored.groupby("target"):
        top = g.nlargest(max(1, len(g) // 4), "disagreement")
        arr = top[pct_cols].to_numpy()
        if not len(arr):
            continue
        most_optimistic = names[arr.argmax(axis=1)]
        most_pessimistic = names[arr.argmin(axis=1)]
        for sf in SCORING_FUNCTIONS:
            rows.append({
                "target": target,
                "scoring_function": sf,
                "most_optimistic_frac": round(float((most_optimistic == sf).mean()), 3),
                "most_pessimistic_frac": round(float((most_pessimistic == sf).mean()), 3),
            })
    return pd.DataFrame(rows)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, frac: float) -> float:
    n = len(labels)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-scores)
    top = labels[order][:k]
    overall = labels.mean()
    return float(top.mean() / overall) if overall > 0 else float("nan")


# ---------------------------------------------------------------------------
# Expensive tier: does it overturn the cheap tier?
# ---------------------------------------------------------------------------
def overturn(data: dict) -> pd.DataFrame | None:
    gbsa, scored, batches = data["gbsa"], data["scored"], data["batches"]
    if gbsa is None or not len(gbsa):
        return None
    ok = gbsa[gbsa["ok"] == True].copy()  # noqa: E712
    if not len(ok):
        return None
    merged = ok.merge(scored, on=["target", "compound_id"], how="inner")
    merged = merged.merge(batches, on=["target", "compound_id"], how="inner")

    rows = []
    for (target, rule), grp in merged.groupby(["target", "rule"]):
        if len(grp) < 5:
            continue
        # GBSA: more negative is better. consensus: higher is better.
        rho = spearman_rho(grp["consensus"], -grp["dg_gbsa"])
        half = max(1, len(grp) // 2)
        top_consensus = set(grp.nlargest(half, "consensus")["compound_id"])
        top_gbsa = set(grp.nsmallest(half, "dg_gbsa")["compound_id"])
        overlap = len(top_consensus & top_gbsa) / half
        rows.append({
            "target": target, "rule": rule, "n_scored": len(grp),
            "spearman_consensus_vs_gbsa": round(float(rho), 3),
            "top_half_agreement": round(overlap, 3),
            "overturn_rate": round(1 - overlap, 3),
            "actives_in_gbsa_top_half": int(
                grp.nsmallest(half, "dg_gbsa")["label"].sum()
            ),
            "actives_in_batch": int(grp["label"].sum()),
        })
    return pd.DataFrame(rows)


def gbsa_enrichment(data: dict) -> pd.DataFrame | None:
    """Does the expensive tier rank actives above decoys *within* a batch?

    This is the question the overturn table cannot answer. A ~50% overturn rate
    says the two tiers disagree; it does not say which one is right. So for each
    batch, rank its GBSA-scored members by dG and ask what fraction of that
    batch's actives land in the better-scoring half. Chance is 50%.

    The test is one-sided binomial and is independent of how the batch was
    chosen, so it isolates the expensive tier's own skill.
    """
    gbsa, scored, batches = data["gbsa"], data["scored"], data["batches"]
    if gbsa is None or not len(gbsa):
        return None
    ok = gbsa[gbsa["ok"] == True]  # noqa: E712
    if not len(ok):
        return None
    df = (batches.merge(ok[["target", "compound_id", "dg_gbsa"]],
                        on=["target", "compound_id"], how="inner")
                 .merge(scored[["target", "compound_id", "label"]],
                        on=["target", "compound_id"], how="inner"))

    rows = []
    for (target, rule), grp in df.groupby(["target", "rule"]):
        half = len(grp) // 2
        if half < 1:
            continue
        n_act = int(grp["label"].sum())
        if n_act == 0:
            continue
        in_top = int(grp.nsmallest(half, "dg_gbsa")["label"].sum())
        rows.append({
            "target": target, "rule": rule, "n_scored": len(grp),
            "actives_scored": n_act, "actives_in_top_half": in_top,
            "frac_in_top_half": round(in_top / n_act, 3),
            "expected_by_chance": round(half / len(grp), 3),
            "p_one_sided": stats.binomtest(
                in_top, n_act, half / len(grp), alternative="greater").pvalue,
        })
    if not rows:
        return None
    per = pd.DataFrame(rows)

    # Pool over targets, per rule, plus an all-rules line.
    pooled_rows = []
    for rule, grp in per.groupby("rule"):
        a, n = int(grp["actives_in_top_half"].sum()), int(grp["actives_scored"].sum())
        pooled_rows.append({
            "rule": rule, "actives_in_top_half": a, "actives_scored": n,
            "frac_in_top_half": round(a / n, 3),
            "p_one_sided": stats.binomtest(a, n, 0.5, alternative="greater").pvalue,
        })
    a, n = int(per["actives_in_top_half"].sum()), int(per["actives_scored"].sum())
    pooled_rows.append({
        "rule": "ALL_RULES_POOLED", "actives_in_top_half": a, "actives_scored": n,
        "frac_in_top_half": round(a / n, 3),
        "p_one_sided": stats.binomtest(a, n, 0.5, alternative="greater").pvalue,
    })
    per.attrs["pooled"] = pd.DataFrame(pooled_rows)
    return per


def tier_auc(data: dict) -> pd.DataFrame | None:
    """Compare the two tiers head to head, on identical compounds.

    The enrichment test shows the expensive tier beats chance. The sharper
    question is whether it beats the *cheap* tier, and that must be asked on the
    same compounds: confounders.csv scores consensus over the whole library,
    while GBSA exists only for batch members. So restrict both to the
    GBSA-scored subset and compute ROC AUC for each.

    MW is included as a control. DUD-E matches decoys to actives on physical
    properties, so AUC(MW) should sit near 0.5; if it did not, any apparent
    skill could be size leaking through. Ligand efficiency (dG per heavy atom)
    is the size-corrected version of the GBSA score.

    Caveat recorded in the table: this subset is selection-biased - it is the
    union of five batches, so its active rate exceeds the library's. These AUCs
    are therefore valid for comparing scores *to each other* on fixed data, not
    as estimates of either score's full-library retrieval.
    """
    gbsa, scored = data["gbsa"], data["scored"]
    batches = data["batches"]
    if gbsa is None or not len(gbsa):
        return None
    ok = gbsa[gbsa["ok"] == True]  # noqa: E712
    if not len(ok):
        return None
    m = (ok[["target", "compound_id", "dg_gbsa"]]
         .merge(scored, on=["target", "compound_id"], how="inner"))
    if not len(m):
        return None
    in_batch = set(zip(batches["target"], batches["compound_id"]))

    rows = []
    for target, grp in m.groupby("target"):
        lab = grp["label"].to_numpy()
        if lab.sum() == 0 or lab.sum() == len(lab):
            continue
        rows.append({
            "target": target,
            "n_scored": len(grp),
            "n_actives": int(lab.sum()),
            "active_rate_subset": round(float(lab.mean()), 4),
            "active_rate_library": round(
                float(scored.loc[scored["target"] == target, "label"].mean()), 4),
            "auc_consensus": round(roc_auc(lab, grp["consensus"].to_numpy()), 3),
            "auc_disagreement": round(
                roc_auc(lab, grp["disagreement"].to_numpy()), 3),
            "auc_gbsa": round(roc_auc(lab, -grp["dg_gbsa"].to_numpy()), 3),
            "auc_gbsa_ligand_efficiency": round(
                roc_auc(lab, -(grp["dg_gbsa"] / grp["heavy_atoms"]).to_numpy()), 3),
            "auc_mw_control": round(roc_auc(lab, grp["mw"].to_numpy()), 3),
            "rho_gbsa_vs_mw": round(float(
                grp["dg_gbsa"].corr(grp["mw"], method="spearman")), 3),
            "all_rows_are_batch_members": bool(all(
                (t, c) in in_batch
                for t, c in zip(grp["target"], grp["compound_id"]))),
        })
    return pd.DataFrame(rows) if rows else None


def cost_model(data: dict, metrics: pd.DataFrame) -> pd.DataFrame | None:
    """Per-tier unit costs and the break-even that makes a cascade worth it.

    `actives_per_core_h` charges the whole cheap tier to every score-based rule
    and nothing to random, so it reads as though random wins by two orders of
    magnitude. That is an artifact of a tier inversion, not a result: here
    docking costs far more per compound than the "expensive" MM-GBSA rescoring,
    because docking runs a conformational search while this MM-GBSA only
    minimises a pose that docking already placed, in a rigid pocket.

    A two-tier cascade only pays off when the expensive tier is genuinely the
    expensive one. A random batch does not escape docking entirely: it must dock
    its own N compounds to have poses to minimise, costing D_rand, and only
    avoids docking the rest of the library. So against a rule that finds k
    actives for a shared cheap tier C, where random finds k_r:

        k / (C + N*c)  >  k_r / (D_rand + N*c)

    which rearranges to c > (k_r*C - k*D_rand) / (N*(k - k_r)). That threshold is
    reported in core-minutes per compound and is the number to quote: it says how
    expensive the second tier must be before selection skill repays the screen.
    A non-positive threshold means the rule already wins at any expensive-tier
    cost, because the library is small enough that docking it all is cheap.
    """
    targets = set(metrics["target"])
    costs = {t: data["costs"].get(t, {}) for t in targets}
    if not costs:
        return None
    machines = set().union(*(data.get("cost_machines", {}).get(t, {"legacy_unrecorded"}) for t in targets))
    if len(machines) > 1:
        print("Cost model omitted: selected targets were timed on different or unknown machines")
        return None
    gbsa = data["gbsa"]
    dock_s = sum(v.get("docking_cost", float("nan")) for v in costs.values())
    resc_s = sum(v.get("rescore_cost", float("nan")) for v in costs.values())
    n_lib = int(data["scored"]["target"].isin(targets).sum())
    cheap_h = (dock_s + resc_s) / 3600

    gbsa_s = float("nan")
    if gbsa is not None and len(gbsa):
        ok = gbsa[(gbsa["ok"] == True) & gbsa["target"].isin(targets)]  # noqa: E712
        if len(ok):
            gbsa_s = float(ok["seconds"].mean())

    pool = metrics.groupby("rule", observed=True).agg(
        actives=("actives", "sum"), n=("n", "sum"))
    if "random" not in pool.index:
        return None
    k_r, N = int(pool.loc["random", "actives"]), int(pool.loc["random", "n"])

    # What random itself pays to dock its own batch members.
    d_rand_h = float((metrics.loc[metrics["rule"] == "random", "n"]
                      * metrics.loc[metrics["rule"] == "random",
                                    "dock_core_s_per_compound"]).sum()) / 3600

    rows = []
    for rule in pool.index:
        if rule == "random":
            continue
        k = int(pool.loc[rule, "actives"])
        if k <= k_r:
            c_h = float("nan")
        else:
            c_h = (k_r * cheap_h - k * d_rand_h) / (N * (k - k_r))
        rows.append({
            "rule": rule, "actives": k, "random_actives": k_r,
            "cheap_tier_core_h_shared": round(cheap_h, 3),
            "random_own_docking_core_h": round(d_rand_h, 3),
            "dock_core_s_per_compound": round(dock_s / n_lib, 2) if n_lib else float("nan"),
            "gbsa_core_s_per_pose": round(gbsa_s, 3),
            "tier_cost_ratio_dock_over_gbsa": round((dock_s / n_lib) / gbsa_s, 1)
            if n_lib and gbsa_s == gbsa_s else float("nan"),
            "breakeven_expensive_core_min_per_compound": round(c_h * 60, 2)
            if c_h == c_h else float("nan"),
            "wins_at_any_cost": bool(c_h == c_h and c_h <= 0),
            "actual_expensive_core_min_per_compound": round(gbsa_s / 60, 4)
            if gbsa_s == gbsa_s else float("nan"),
            "shortfall_factor": round((c_h * 3600) / gbsa_s, 1)
            if c_h == c_h and c_h > 0 and gbsa_s == gbsa_s and gbsa_s
            else float("nan"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def bar_by_rule(ax, df: pd.DataFrame, value: str, targets: list[str], fmt="{:.0f}"):
    n_rules = len(SELECTION_RULES)
    width = 0.8 / n_rules
    x = np.arange(len(targets))
    for i, rule in enumerate(SELECTION_RULES):
        vals = []
        for t in targets:
            sel = df[(df["target"] == t) & (df["rule"] == rule)]
            vals.append(float(sel[value].iloc[0]) if len(sel) else 0.0)
        pos = x + (i - (n_rules - 1) / 2) * width
        ax.bar(pos, vals, width * 0.9, color=RULE_COLORS[rule],
               label=RULE_LABELS[rule].replace("\n", " "))
        for xp, v in zip(pos, vals):
            ax.text(xp, v, fmt.format(v), ha="center", va="bottom",
                    fontsize=8, color="#52514e")
    ax.set_xticks(x)
    ax.set_xticklabels(targets)


def fig_actives(metrics: pd.DataFrame, targets: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    bar_by_rule(axes[0], metrics, "actives", targets)
    style_axes(axes[0], "Actives recovered in batch",
               f"Actives found per {BATCH_SIZE}-compound batch")
    bar_by_rule(axes[1], metrics, "active_scaffolds", targets)
    style_axes(axes[1], "Distinct scaffolds among actives",
               "Chemotype diversity of recovered actives")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_actives_and_diversity.png", dpi=200,
                facecolor=SURFACE)
    plt.close(fig)


def fig_scatter(scored: pd.DataFrame, targets: list[str]) -> None:
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.8),
                             facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, target in zip(axes, targets):
        g = scored[scored["target"] == target]
        dec, act = g[g["label"] == 0], g[g["label"] == 1]
        ax.scatter(dec["consensus"], dec["disagreement"], s=5, c="#c3c2b7",
                   alpha=0.5, linewidths=0, label="Decoy")
        ax.scatter(act["consensus"], act["disagreement"], s=14, c=C_BLUE,
                   alpha=0.9, linewidths=0, label="Active")
        style_axes(ax, "Disagreement (SD of percentile rank)", target)
        ax.set_xlabel("Consensus (mean percentile rank)", color="#52514e",
                      fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_consensus_vs_disagreement.png", dpi=200,
                facecolor=SURFACE)
    plt.close(fig)


def fig_properties(scored: pd.DataFrame, batches: pd.DataFrame) -> None:
    """The confounder check: are high-disagreement compounds just bigger?"""
    merged = scored.merge(batches, on=["target", "compound_id"], how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    for ax, prop, label in zip(
        axes, ("mw", "n_rot"), ("Molecular weight (Da)", "Rotatable bonds")
    ):
        series = [merged[merged["rule"] == r][prop].dropna().to_numpy()
                  for r in SELECTION_RULES]
        parts = ax.boxplot(series, widths=0.55, patch_artist=True,
                           medianprops=dict(color=INK, linewidth=1.4),
                           flierprops=dict(marker=".", markersize=3,
                                           markerfacecolor=MUTED,
                                           markeredgecolor="none"))
        for patch, rule in zip(parts["boxes"], SELECTION_RULES):
            patch.set_facecolor(RULE_COLORS[rule])
            patch.set_alpha(0.75)
            patch.set_edgecolor("#c3c2b7")
        ax.set_xticklabels([RULE_LABELS[r] for r in SELECTION_RULES], fontsize=8)
        style_axes(ax, label, label)
    fig.suptitle("Property control: is disagreement a proxy for size?",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_property_control.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_scoring_functions(scored: pd.DataFrame, targets: list[str]) -> None:
    """Per-function and consensus enrichment, to show what the ensemble buys."""
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    names = SCORING_FUNCTIONS + ["consensus"]
    width = 0.8 / len(targets)
    x = np.arange(len(names))
    colors = [C_BLUE, C_ORANGE, C_AQUA]
    for i, target in enumerate(targets):
        g = scored[scored["target"] == target]
        vals = []
        for name in names:
            col = f"pct_{name}" if name in SCORING_FUNCTIONS else "consensus"
            vals.append(enrichment_factor(g["label"].to_numpy(),
                                          g[col].to_numpy(), 0.05))
        pos = x + (i - (len(targets) - 1) / 2) * width
        ax.bar(pos, vals, width * 0.9, color=colors[i % len(colors)], label=target)
        for xp, v in zip(pos, vals):
            ax.text(xp, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7,
                    color="#52514e")
    ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_scoring", "") for n in names], fontsize=8)
    style_axes(ax, "Enrichment factor at 5%",
               "Early enrichment of each scoring function and their consensus")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_scoring_functions.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_gbsa(data: dict) -> None:
    gbsa, scored, batches = data["gbsa"], data["scored"], data["batches"]
    if gbsa is None or not len(gbsa):
        return
    ok = gbsa[gbsa["ok"] == True]  # noqa: E712
    merged = ok.merge(scored, on=["target", "compound_id"]).merge(
        batches, on=["target", "compound_id"]
    )
    if not len(merged):
        return
    targets = sorted(merged["target"].unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.8),
                             facecolor=SURFACE, squeeze=False)
    for ax, target in zip(axes[0], targets):
        g = merged[merged["target"] == target]
        dec, act = g[g["label"] == 0], g[g["label"] == 1]
        ax.scatter(dec["consensus"], dec["dg_gbsa"], s=10, c="#c3c2b7",
                   linewidths=0, label="Decoy")
        ax.scatter(act["consensus"], act["dg_gbsa"], s=22, c=C_BLUE,
                   linewidths=0, label="Active")
        if len(g) > 5:
            rho = spearman_rho(g["consensus"], -g["dg_gbsa"])
            ax.annotate(f"Spearman rho = {rho:+.2f}", xy=(0.03, 0.04),
                        xycoords="axes fraction", fontsize=8, color="#52514e")
        style_axes(ax, "MM-GBSA dG (kcal/mol)", target)
        ax.set_xlabel("Consensus percentile", color="#52514e", fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Does the expensive tier agree with the cheap tier?",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_gbsa_vs_consensus.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_enrichment(enr: pd.DataFrame | None) -> None:
    """The expensive tier's own skill, independent of the selection rule.

    Left: fraction of each batch's actives that MM-GBSA puts in its better
    half, per target and rule, against the 50% chance line. Right: the same
    pooled over targets with exact binomial intervals.
    """
    if enr is None or not len(enr):
        return
    pooled_df = enr.attrs.get("pooled")
    if pooled_df is None:
        return
    targets = sorted(enr["target"].unique())
    rules = [r for r in SELECTION_RULES if r in set(enr["rule"])]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.55, 1]})

    ax = axes[0]
    width = 0.8 / max(1, len(rules))
    for i, rule in enumerate(rules):
        xs, ys = [], []
        for j, target in enumerate(targets):
            row = enr[(enr["target"] == target) & (enr["rule"] == rule)]
            if len(row):
                xs.append(j + (i - (len(rules) - 1) / 2) * width)
                ys.append(float(row["frac_in_top_half"].iloc[0]))
        ax.bar(xs, ys, width=width * 0.9, color=RULE_COLORS.get(rule, C_BLUE),
               linewidth=0, label=flat_label(rule))
    ax.axhline(0.5, color=INK, linestyle="--", linewidth=1.1)
    ax.annotate("chance", xy=(len(targets) - 0.45, 0.515), fontsize=8, color=MUTED)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(targets)
    ax.set_ylim(0, 1.05)
    style_axes(ax, "Fraction of actives in MM-GBSA top half", "By target and rule")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")

    ax = axes[1]
    pl = pooled_df[pooled_df["rule"] != "ALL_RULES_POOLED"]
    pl = pl.set_index("rule").reindex([r for r in SELECTION_RULES
                                       if r in set(pl["rule"])]).reset_index()
    ys = np.arange(len(pl))
    los, his = zip(*[wilson(int(a), int(n)) for a, n in
                     zip(pl["actives_in_top_half"], pl["actives_scored"])])
    fracs = pl["frac_in_top_half"].to_numpy(dtype=float)
    ax.barh(ys, fracs, color=[RULE_COLORS.get(r, C_BLUE) for r in pl["rule"]],
            linewidth=0, height=0.62)
    ax.errorbar(fracs, ys, xerr=[fracs - np.array(los), np.array(his) - fracs],
                fmt="none", ecolor=INK, elinewidth=1.1, capsize=3)
    for y, (a, n) in enumerate(zip(pl["actives_in_top_half"], pl["actives_scored"])):
        ax.annotate(f"{a}/{n}", xy=(0.03, y), va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=INK, linestyle="--", linewidth=1.1)
    ax.set_yticks(ys)
    ax.set_yticklabels([flat_label(r) for r in pl["rule"]],
                       fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    style_axes(ax, "", "Pooled over targets (95% Wilson)")
    ax.set_xlabel("Fraction of actives in MM-GBSA top half",
                  color="#52514e", fontsize=9)

    allrow = pooled_df[pooled_df["rule"] == "ALL_RULES_POOLED"].iloc[0]
    fig.suptitle(
        f"The expensive tier ranks actives above decoys regardless of how the "
        f"batch was chosen:  {allrow['frac_in_top_half']:.1%} of "
        f"{int(allrow['actives_scored'])} actives, p = {allrow['p_one_sided']:.1e}",
        color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "fig6_gbsa_enrichment.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    data = load()
    targets = sorted(data["scored"]["target"].unique())
    print(f"targets with results: {targets}")

    metrics = build_metrics(data)
    metrics.to_csv(RESULTS / "metrics_by_rule.csv", index=False)
    metrics[["target", "rule", "n", "gbsa_succeeded", "gbsa_failed", "gbsa_missing"]].to_csv(
        RESULTS / "gbsa_coverage.csv", index=False)
    if data["gbsa"] is not None:
        data["gbsa"].loc[data["gbsa"]["ok"] == False].to_csv(  # noqa: E712
            RESULTS / "gbsa_failures.csv", index=False)
    print("\n=== per target / rule ===")
    print(metrics[["target", "rule", "n", "actives", "hit_rate", "scaffolds",
                   "active_scaffolds", "actives_per_core_h"]].to_string(index=False))

    pool = pooled(metrics)
    pool.to_csv(RESULTS / "metrics_pooled.csv", index=False)
    print("\n=== pooled over targets ===")
    print(pool.to_string(index=False))

    sig = significance(metrics)
    if sig:
        pd.DataFrame(sig).to_csv(RESULTS / "significance.csv", index=False)
        print("\n=== significance ===")
        print(pd.DataFrame(sig).to_string(index=False))

    conf = confounders(data)
    conf.to_csv(RESULTS / "confounders.csv", index=False)
    print("\n=== confounders ===")
    print(conf.to_string(index=False))

    dis = dissent(data)
    dis.to_csv(RESULTS / "dissent.csv", index=False)
    print("\n=== who dissents on contentious compounds ===")
    print(dis.to_string(index=False))

    ot = overturn(data)
    if ot is not None:
        ot.to_csv(RESULTS / "overturn.csv", index=False)
        print("\n=== expensive tier vs cheap tier ===")
        print(ot.to_string(index=False))

    enr = gbsa_enrichment(data)
    if enr is not None:
        enr.to_csv(RESULTS / "gbsa_enrichment.csv", index=False)
        pl = enr.attrs["pooled"]
        pl.to_csv(RESULTS / "gbsa_enrichment_pooled.csv", index=False)
        print("\n=== does the expensive tier rank actives above decoys? ===")
        print(enr.to_string(index=False))
        print("\n-- pooled over targets (chance = 0.500) --")
        print(pl.to_string(index=False))

    ta = tier_auc(data)
    if ta is not None:
        ta.to_csv(RESULTS / "tier_auc.csv", index=False)
        print()
        print("=== expensive vs cheap tier, same compounds (ROC AUC) ===")
        print(ta[["target", "n_scored", "n_actives", "auc_consensus",
                  "auc_disagreement", "auc_gbsa",
                  "auc_gbsa_ligand_efficiency", "auc_mw_control",
                  "rho_gbsa_vs_mw"]].to_string(index=False))
        print("  (auc_mw_control near 0.5 means size is not driving the GBSA result;")
        print("   the subset is selection-biased, so compare scores, not absolutes)")

    cm = cost_model(data, metrics)
    if cm is not None:
        cm.to_csv(RESULTS / "cost_model.csv", index=False)
        print("\n=== cost model: measured costs and hypothetical break-even ===")
        r0 = cm.iloc[0]
        print(f"  docking      {r0['dock_core_s_per_compound']:>8.2f} core-s per compound")
        if np.isfinite(r0['gbsa_core_s_per_pose']):
            print(f"  MM-GBSA      {r0['gbsa_core_s_per_pose']:>8.3f} core-s per pose")
            print(f"  docking / MM-GBSA unit-cost ratio: {r0['tier_cost_ratio_dock_over_gbsa']:.1f}")
        else:
            print("  No measured MM-GBSA cost for these targets; break-even is hypothetical.")
        print("\n  break-even expensive-tier cost for each rule to beat random:")
        print(cm[["rule", "actives", "breakeven_expensive_core_min_per_compound",
                  "actual_expensive_core_min_per_compound",
                  "shortfall_factor"]].to_string(index=False))
    else:
        (RESULTS / "cost_model.csv").unlink(missing_ok=True)

    fig_actives(metrics, targets)
    fig_scatter(data["scored"], targets)
    fig_properties(data["scored"], data["batches"])
    fig_scoring_functions(data["scored"], targets)
    fig_gbsa(data)
    fig_enrichment(enr)
    print(f"\nfigures written to {FIGURES}")


if __name__ == "__main__":
    main()
