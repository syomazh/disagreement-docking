"""Recover per-target docking CPU cost, excluding chunks that were suspended.

Two problems made this necessary.

1. The long-running docking process was started before dock.py learned to write
   results/docking_cost.json per target, so it never recorded cdk2 or aa2ar.
   Its stdout is also no longer reachable.

2. More importantly, what dock.py calls `core_seconds` is the sum of per-chunk
   *wall* times (see dock_chunk: time.perf_counter around subprocess.run). That
   equals core-seconds only while every worker holds a core continuously. It
   does not when the machine sleeps or the OS throttles the process tree, and
   both happened: cdk2's first eight chunks were in flight through an overnight
   sleep and show 15.6-16.4 h elapsed against 0.8-1.9 h for the other 24. Left
   in, they would inflate cdk2's docking bill roughly fourfold.

The reconstruction uses the same quantity from the filesystem. smina writes
poses progressively into poses_chunk_NN.tmp.sdf and dock.py renames it; a
Windows rename carries the source's creation time across, so

    creation time ~ when that chunk's smina began writing
    last write    = when that chunk's smina finished

Suspended chunks are separated by an order-of-magnitude gap, not by being
merely slow: within a target, honest chunk-to-chunk variation is about 3x
(ampc spans 0.34-1.08 h purely from ligand size and flexibility), while a
slept-through chunk is 10x+ the median. Outliers above OUTLIER_FACTOR x the
median are therefore dropped and replaced with the mean of the surviving
chunks, which assumes only that the lost chunks were not systematically harder
than the rest - true here, because split_sdf assigns molecules round-robin.

The substitution is validated by leave-k-out on ampc, whose true total is known
exactly: k chunks are hidden, estimated from the rest, and compared.

Run:  python scripts/reconstruct_cost.py            # report only
      python scripts/reconstruct_cost.py --write    # merge into docking_cost.json
"""
from __future__ import annotations

import json
import random
import re
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import RESULTS, TARGETS, WORK  # noqa: E402
from src.dock import CHUNKS_PER_CORE  # noqa: E402

CHUNK_RE = re.compile(r"^poses_chunk_(\d+)\.sdf$")

# A chunk slower than this multiple of the target's median was not computing
# for most of that interval. Set well above honest ligand-driven variation
# (~3x) and well below a slept-through chunk (~10x+).
OUTLIER_FACTOR = 4.0


def chunk_elapsed(target: str) -> dict[int, float]:
    """Seconds from first pose written to last, per finished chunk."""
    cdir = WORK / target / "chunks"
    if not cdir.is_dir():
        return {}
    out: dict[int, float] = {}
    for p in sorted(cdir.iterdir()):
        m = CHUNK_RE.match(p.name)
        if not m:
            continue
        st = p.stat()
        start = getattr(st, "st_birthtime", st.st_ctime)
        if st.st_mtime > start:
            out[int(m.group(1))] = st.st_mtime - start
    return out


def estimate(elapsed: dict[int, float], n_expected: int) -> dict:
    """Total core-seconds over n_expected chunks, ignoring suspended ones."""
    vals = list(elapsed.values())
    med = stats.median(vals)
    clean = [v for v in vals if v <= OUTLIER_FACTOR * med]
    dropped = [v for v in vals if v > OUTLIER_FACTOR * med]
    mean_clean = stats.fmean(clean)
    missing = n_expected - len(clean)
    return {
        "n_found": len(vals),
        "n_clean": len(clean),
        "n_dropped": len(dropped),
        "n_substituted": missing,
        "mean_clean_h": mean_clean / 3600,
        "core_seconds": sum(clean) + missing * mean_clean,
        "dropped_h": sorted(round(v / 3600, 2) for v in dropped),
    }


def validate_on_ampc(n_expected: int) -> None:
    """Hide k chunks, estimate them, compare against the known true total."""
    el = chunk_elapsed("ampc")
    if len(el) < n_expected:
        print("  (ampc incomplete; skipping validation)")
        return
    truth = sum(el.values())
    print(f"  ampc true total: {truth/3600:.2f} core-h over {len(el)} chunks")
    rng = random.Random(0)
    for k in (4, 8, 12):
        errs = []
        for _ in range(400):
            keep = dict(rng.sample(sorted(el.items()), len(el) - k))
            est = estimate(keep, n_expected)["core_seconds"]
            errs.append(100.0 * (est - truth) / truth)
        lo, hi = min(errs), max(errs)
        print(f"  hide {k:2d} of {len(el)}: mean error {stats.fmean(errs):+.2f}%  "
              f"worst case {lo:+.1f}% to {hi:+.1f}%")


def main() -> None:
    write = "--write" in sys.argv
    n_expected = 8 * CHUNKS_PER_CORE  # the run used 8 logical cores

    print("=== validation of the substitution step, on ampc ===")
    validate_on_ampc(n_expected)

    path = RESULTS / "docking_cost.json"
    existing = json.loads(path.read_text()) if path.exists() else []
    by_target = {r["target"]: r for r in existing}

    print(f"\n=== per-target reconstruction ({n_expected} chunks expected) ===")
    merged = []
    for target in TARGETS:
        el = chunk_elapsed(target)
        if not el:
            print(f"{target:8} no finished chunks yet")
            continue
        e = estimate(el, n_expected)
        prev = by_target.get(target)
        measured = prev.get("core_seconds") if prev else None

        line = (f"{target:8} {e['n_clean']:2d} clean + {e['n_substituted']:2d} substituted"
                f" @ {e['mean_clean_h']:.2f} h -> {e['core_seconds']/3600:6.2f} core-h")
        if e["n_dropped"]:
            line += f"   dropped {e['n_dropped']} suspended chunk(s): {e['dropped_h']} h"
        print(line)
        if measured:
            err = 100.0 * (e["core_seconds"] - measured) / measured
            print(f"{'':8} dock.py recorded {measured/3600:.2f} core-h ({err:+.1f}%); keeping the recorded value")
            merged.append(prev)
            continue

        merged.append({
            "target": target,
            "n_chunks": e["n_clean"] + e["n_substituted"],
            "wall_seconds": None,
            "core_seconds": round(e["core_seconds"], 1),
            "chunk_failures": 0,
            "poses_kept": None,
            "reconstruction": {
                "method": "chunk file creation-to-modification intervals",
                "n_clean": e["n_clean"],
                "n_dropped_suspended": e["n_dropped"],
                "n_substituted_with_mean": e["n_substituted"],
                "dropped_elapsed_h": e["dropped_h"],
                "mean_clean_chunk_h": round(e["mean_clean_h"], 3),
            },
            "note": ("core_seconds reconstructed: the docking process predated the "
                     "per-target cost recording in dock.py. Chunks that were in "
                     "flight while the machine slept are excluded and replaced by "
                     "the mean of the chunks that ran uninterrupted. See "
                     "scripts/reconstruct_cost.py for the method and its "
                     "leave-k-out validation against ampc."),
        })

    if write:
        path.write_text(json.dumps(merged, indent=2))
        print(f"\nwrote {path}")
    else:
        print("\n(report only; pass --write to merge into docking_cost.json)")


if __name__ == "__main__":
    main()
