"""Validation checks for the MM-GBSA stage.

Two things are easy to get wrong in a hand-assembled OpenMM system and both are
checked here rather than assumed:

1. **Energy scale.** If the protein's nonbonded exceptions are not carried over
   from the Amber14 system, bonded neighbours interact at full Coulomb strength
   and the pocket self-energy reaches ~1e8 kJ/mol. The binding energy is a
   difference of such numbers, so the baseline must stay small.

2. **Numerical precision.** OpenMM's CPU platform accumulates nonbonded
   energies in single precision. The production runs use it for speed, so the
   binding energies it produces are compared against the double-precision
   Reference platform on the same poses. Agreement to well under 0.1 kcal/mol
   means the fast platform is safe for ranking compounds.

Run:  python -m tests.check_mmgbsa [target] [n_poses]
"""
from __future__ import annotations

import sys
import math
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import src.mmgbsa as M  # noqa: E402
from src.config import WORK  # noqa: E402

SANE_POCKET_ENERGY_KJ = 1e7   # anything above this means exceptions are missing
PRECISION_TOLERANCE_KCAL = 0.1


def load_poses(target: str, n: int) -> list[tuple[str, str]]:
    for candidate in ("poses_top.sdf", "pilot_out.sdf"):
        path = WORK / target / candidate
        if path.exists():
            break
    else:
        raise SystemExit(f"no poses found for {target}")
    records = [r for r in path.read_text().split("$$$$\n") if r.strip()]
    out = []
    for rec in records[:n]:
        out.append((rec.lstrip().splitlines()[0].strip(), rec))
    print(f"using {len(out)} pose(s) from {path.name}")
    return out


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "ampc"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if n <= 0:
        raise SystemExit("n_poses must be positive")
    poses = load_poses(target, n)
    if not poses:
        raise SystemExit("No poses available for validation")
    failed = False

    results: dict[str, list[float]] = {}
    for platform in ("CPU", "Reference"):
        M.PLATFORM_NAME = platform
        M._POCKETS.clear()
        t0 = time.perf_counter()
        pocket = M.get_pocket(target)
        energies = []
        for name, record in poses:
            r = M.score_pose(target, name, record)
            if not r["ok"]:
                failed = True
                print(f"  {platform} {name}: FAILED {r['error']}")
                energies.append(float("nan"))
            else:
                energies.append(r["dg_gbsa"])
                failed |= not math.isfinite(r["dg_gbsa"])
        results[platform] = energies
        print(f"{platform:<10} pocket {pocket.n_atoms:5d} atoms, "
              f"net charge {pocket.net_charge:+d}, "
              f"self-energy {pocket.energy:,.1f} kJ/mol, "
              f"{time.perf_counter() - t0:.1f}s")
        if not math.isfinite(pocket.energy) or abs(pocket.energy) > SANE_POCKET_ENERGY_KJ:
            failed = True
            print(f"  FAIL: pocket self-energy exceeds {SANE_POCKET_ENERGY_KJ:.0e} "
                  f"kJ/mol - nonbonded exceptions are probably missing")

    print("\n  pose                      CPU        Reference    diff (kcal/mol)")
    worst = 0.0
    for (name, _), a, b in zip(poses, results["CPU"], results["Reference"]):
        diff = abs(a - b)
        if not math.isfinite(diff):
            failed = True
            worst = float("inf")
        else:
            worst = max(worst, diff)
        print(f"  {name:<20} {a:10.4f} {b:12.4f} {diff:14.5f}")
    print(f"\nlargest CPU vs Reference discrepancy: {worst:.5f} kcal/mol "
          f"(tolerance {PRECISION_TOLERANCE_KCAL})")
    failed |= worst >= PRECISION_TOLERANCE_KCAL
    print("FAIL" if failed else "PASS")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
