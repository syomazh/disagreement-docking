"""Atomic checkpoints and stable partitions for restartable smina stages."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from rdkit import Chem

from src.config import cost_path, stamp_machine


def atomic_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sdf_ids(path: Path) -> set[str]:
    """Require every record to parse and have a name; multiple poses are allowed."""
    if not path.exists() or not path.stat().st_size:
        return set()
    names = set()
    for mol in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False):
        if mol is None or not mol.HasProp("_Name") or not mol.GetProp("_Name").strip():
            raise ValueError(f"Invalid or unnamed SDF record in {path}")
        names.add(mol.GetProp("_Name"))
    return names


def complete_sdf(path: Path, expected: set[str]) -> bool:
    try:
        return bool(expected) and sdf_ids(path) == expected
    except (ValueError, OSError):
        return False


def stable_chunks(source: Path, count: int, directory: Path, split, signature: dict) -> list[Path]:
    """Reuse the original partition, independent of a resumed job's CPU count."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    identity = {"source_sha256": digest(source), "settings": signature}
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if any(saved.get(k) != v for k, v in identity.items()):
            raise RuntimeError(f"Inputs/settings changed for {directory}; use a new work directory")
        chunks = [directory / item["name"] for item in saved["chunks"]]
        if any(not p.exists() or digest(p) != item["sha256"]
               for p, item in zip(chunks, saved["chunks"])):
            raise RuntimeError(f"Chunk inputs changed in {directory}; restore the original partition")
        return chunks

    chunks = [p for p in sorted(directory.glob("chunk_*.sdf")) if p.stat().st_size]
    if chunks:
        records = lambda p: [r.strip() for r in p.read_text().split("$$$$") if r.strip()]
        if Counter(r for p in chunks for r in records(p)) != Counter(records(source)):
            raise RuntimeError(f"Legacy chunks in {directory} do not cover the input exactly; "
                               "restore the original chunks or use a new work directory")
        print(f"  reusing {len(chunks)} original chunks (worker count may change)", flush=True)
    else:
        chunks = split(source, count, directory)
    if not chunks:
        raise RuntimeError(f"No molecules in {source}")
    atomic_json(manifest, {**identity, "chunks": [
        {"name": p.name, "sha256": digest(p)} for p in chunks]})
    return chunks


def timing_path(output: Path) -> Path:
    return output.with_name(output.name + ".cost.json")


def elapsed_cost(output: Path) -> float:
    path = timing_path(output)
    if not path.exists():
        return float("nan")  # historical checkpoints are not free computation
    value = json.loads(path.read_text()).get("core_seconds")
    return float(value) if value is not None else float("nan")


def record_attempt(output: Path, elapsed: float, success: bool) -> float:
    path = timing_path(output)
    previous = json.loads(path.read_text()) if path.exists() else {}
    total = float(previous.get("core_seconds", 0)) + elapsed
    atomic_json(path, stamp_machine({
        "core_seconds": total,
        "attempts": previous.get("attempts", 0) + 1,
        "last_attempt_ok": success,
        "measurement": "single-worker elapsed seconds; includes any sleep/throttling",
    }))
    return total


def stage_cost(stem: str, target: str, seconds: list[float], **fields) -> dict:
    """Persist each target immediately; never replace unknown old timings with zero."""
    path = cost_path(stem)
    previous = json.loads(path.read_text()) if path.exists() else []
    old = [r for r in previous if r.get("target") == target]
    if len(old) > 1:
        raise RuntimeError(f"Duplicate cost records for {target} in {path}")
    missing = sum(not math.isfinite(x) for x in seconds)
    trusted = bool(old) and old[0].get("complete") is not False and (
        old[0].get("cost_source") in ("measured", "reconstructed")
        or old[0].get("complete") is True
        or (old[0].get("failures") == 0 and old[0].get("n_compounds", 0) > 0)
        or (old[0].get("chunk_failures") == 0 and (old[0].get("poses_kept") or 0) > 0)
    )
    if missing and trusted and old[0].get("core_seconds") is not None:
        print(f"  preserving existing {target} cost; {missing} legacy chunks lack timings")
        return old[0]
    record = stamp_machine({
        "target": target, **fields,
        "core_seconds": None if missing else round(sum(seconds), 3),
        "known_core_seconds": round(sum(s for s in seconds if math.isfinite(s)), 3),
        "chunks_without_timing": missing,
        "cost_source": "incomplete" if missing else "chunk_checkpoints",
    })
    atomic_json(path, [r for r in previous if r.get("target") != target] + [record])
    return record
