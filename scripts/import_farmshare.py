"""Import and analyze FarmShare results in a fresh directory, preserving local results."""
from __future__ import annotations

import datetime
import argparse
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path, help="New directory for imported data and analysis")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = (args.destination or root / "work" / f"farmshare_import_{stamp}").resolve()
    destination.mkdir(parents=True, exist_ok=False)
    targets = set()
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            if not member.isfile() or not re.fullmatch(
                r"(?:work/[a-z0-9]+/(?:library|scores)\.csv|results/(?:docking|rescore)_cost_[a-z0-9]+\.json)",
                member.name,
            ):
                raise ValueError(f"Unexpected archive member: {member.name}")
            out = destination / member.name
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                out.write_bytes(source.read())
            if member.name.startswith("work/"):
                targets.add(member.name.split("/")[1])
    if not targets:
        raise RuntimeError("Archive contains no targets")
    env = dict(os.environ, DD_WORK_DIR=str(destination / "work"),
               DD_RESULTS_DIR=str(destination / "results"),
               DD_FIGURES_DIR=str(destination / "figures"), DD_TARGETS=",".join(sorted(targets)))
    env.pop("DD_COST_SHARD", None)
    for args in (["scripts/merge_costs.py", "--write"], ["-m", "src.select"], ["-m", "src.analyze"]):
        subprocess.run([sys.executable, *args], cwd=root, env=env, check=True)
    print(f"\nFarmShare analysis: {destination}")
    print("Original local results and figures were preserved. No MM-GBSA was run on these targets.")


if __name__ == "__main__":
    main()
