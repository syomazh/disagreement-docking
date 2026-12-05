"""Export completed targets, including costs even after a previous shard merge.

Uses only the standard library. Usage: python farmshare/collect.py [egfr hivpr ...]
"""
from __future__ import annotations

import csv
import io
import json
import math
import sys
import tarfile
from pathlib import Path

TARGETS = ["egfr", "hivpr", "fa10", "adrb2", "pparg", "ada"]
FUNCTIONS = ["vina", "vinardo", "ad4_scoring", "dkoes_scoring", "dkoes_fast"]


def collect(root: Path, targets: list[str]) -> Path:
    files, costs, completed = [], {}, []
    for target in targets:
        if not target.isalnum():
            raise ValueError(f"Invalid target: {target}")
        library = root / "work" / target / "library.csv"
        scores = library.with_name("scores.csv")
        if not library.exists() or not scores.exists():
            print(f"Skipping unfinished target {target}")
            continue
        with library.open(newline="") as fh:
            lib_rows = list(csv.DictReader(fh))
        with scores.open(newline="") as fh:
            score_rows = list(csv.DictReader(fh))
        ids = {r["compound_id"] for r in lib_rows}
        if (not ids or len(ids) != len(lib_rows) or len(score_rows) != len(ids)
                or {r["compound_id"] for r in score_rows} != ids
                or not all(math.isfinite(float(r[sf])) for r in score_rows for sf in FUNCTIONS)):
            raise RuntimeError(f"Incomplete or invalid library/scores for {target}")
        for stem in ("docking_cost", "rescore_cost"):
            shard = root / "results" / f"{stem}_{target}.json"
            source = shard if shard.exists() else root / "results" / f"{stem}.json"
            rows = json.loads(source.read_text()) if source.exists() else []
            if isinstance(rows, dict):
                rows = [rows]
            rows = [r for r in rows if r.get("target") == target]
            if len(rows) != 1:
                raise RuntimeError(f"Expected one {stem} record for {target}; found {len(rows)}")
            if rows[0].get("complete") is False:
                raise RuntimeError(f"{target}/{stem} is still incomplete")
            costs[f"results/{stem}_{target}.json"] = json.dumps(rows, indent=2).encode()
        files.extend([library, scores])
        completed.append(target)
    if not completed:
        raise RuntimeError("No completed targets to collect")
    out = root / "farmshare_results.tar.gz"
    tmp = out.with_name(out.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(root).as_posix())
        for name, payload in costs.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    tmp.replace(out)
    print(f"Wrote {out}; completed targets: {','.join(completed)}")
    print("Import into a separate directory, then set DD_WORK_DIR and DD_RESULTS_DIR.")
    return out


if __name__ == "__main__":
    collect(Path(__file__).resolve().parent.parent, sys.argv[1:] or TARGETS)
