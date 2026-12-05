"""Fold per-target cost shards back into the shared ledgers.

Cluster array tasks each write their own cost file (see cost_path in
src/config.py) because a shared read-modify-write would lose records when six
targets finish at once. This merges them:

    results/docking_cost_egfr.json  +  results/docking_cost_hivpr.json  + ...
        -> results/docking_cost.json

Records already in the shared ledger are kept and are never overwritten by a
shard, so re-running is safe and a locally measured value always wins over one
that arrived from elsewhere. Later entries for the same target replace earlier
ones within the shards themselves, so a requeued task that re-ran a target
supersedes its own earlier record.

Run:  python scripts/merge_costs.py              # report
      python scripts/merge_costs.py --write      # merge; retain shards for export
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import RESULTS  # noqa: E402
from src.checkpoint import atomic_json  # noqa: E402

STEMS = ("docking_cost", "rescore_cost")

# Suffixes that look like a shard to the glob but are not one. `*_raw.json` is
# the archive written when a ledger is de-duplicated by hand; treating it as a
# shard would re-import superseded records and then delete the only copy of the
# originals. Any new sibling file named <stem>_<something>.json must be added
# here or it will be swept up and removed by --write.
RESERVED_SUFFIXES = {"raw", "archive", "backup", "old"}


def shard_target(path: Path, stem: str) -> str | None:
    """The target a shard belongs to, or None if the file is not a shard."""
    suffix = path.stem[len(stem) + 1:]
    return None if suffix in RESERVED_SUFFIXES else suffix


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else [data]


def main() -> None:
    write = "--write" in sys.argv
    for stem in STEMS:
        base = RESULTS / f"{stem}.json"
        candidates = sorted(RESULTS.glob(f"{stem}_*.json"))
        shards, skipped = [], []
        for c in candidates:
            (shards if shard_target(c, stem) else skipped).append(c)
        for c in skipped:
            print(f"  {stem}: skipping {c.name} (reserved, not a shard)")
        if not shards:
            print(f"{stem}: no shards")
            continue

        merged: dict[str, dict] = {}
        for rec in load(base):
            if "target" in rec:
                merged[rec["target"]] = rec
        kept = set(merged)
        hosts = {r.get("machine", "unrecorded") for r in merged.values()}

        added = []
        for shard in shards:
            for rec in load(shard):
                t = rec.get("target")
                if t != shard_target(shard, stem):
                    raise ValueError(f"{shard.name} contains an unexpected target: {t}")
                if t in kept:
                    if (merged[t].get("core_seconds") is not None
                            and merged[t].get("complete") is not False):
                        print(f"  {stem}: {t} already in the shared ledger, shard ignored")
                        continue
                merged[t] = rec
                added.append(t)
                hosts.add(rec.get("machine", "unrecorded"))

        print(f"{stem}: {len(shards)} shard(s), {len(set(added))} target(s) added "
              f"-> {len(merged)} total ({', '.join(sorted(merged))})")

        if len(hosts) > 1:
            print(f"  !! {stem}: records come from {len(hosts)} machines "
                  f"({', '.join(sorted(hosts))}).")
            print(f"  !! core-seconds are NOT comparable across machines, so any "
                  f"pooled cost figure mixing them is meaningless.")
            print(f"  !! Report per-target costs, or re-time one target on each "
                  f"machine to get a scaling factor.")

        if write:
            atomic_json(base, list(merged.values()))
            print(f"  wrote {base.name}; retained shards for export and recovery")

    if not write:
        print("\n(report only; pass --write to merge)")


if __name__ == "__main__":
    main()
