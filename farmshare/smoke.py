"""Two-compound end-to-end check before submitting hours of cluster docking."""
from src.config import TARGETS
from src.prepare import prepare_target
from src.dock import dock_target
from src.rescore import rescore_target


def main():
    target = next(iter(TARGETS))
    prepare_target(target, {"n_actives": 1, "n_decoys": 1})
    dock_target(target)
    rescore_target(target)
    print("SMOKE CHECK PASSED: preparation, docking and all five scoring functions")


if __name__ == "__main__":
    main()
