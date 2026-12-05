"""Regression tests for interrupted jobs, accounting, validation and export.

Run: python -m unittest tests.check_recovery -v
All writes and simulated smina calls use temporary directories.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from rdkit import Chem

import src.checkpoint as C
import src.dock as D
import src.rescore as R
import src.analyze as A
from farmshare.collect import collect, FUNCTIONS


def write_sdf(path, n=8):
    with Chem.SDWriter(str(path)) as writer:
        for i in range(n):
            mol = Chem.MolFromSmiles("CC")
            mol.SetProp("_Name", f"C{i}")
            writer.write(mol)


def fake_smina(cmd, **kwargs):
    source = Path(cmd[cmd.index("--ligand") + 1])
    out = Path(cmd[cmd.index("--out") + 1])
    with Chem.SDWriter(str(out)) as writer:
        for mol in Chem.SDMolSupplier(str(source), removeHs=False, sanitize=False):
            mol.SetProp("minimizedAffinity", "-7.5")
            writer.write(mol)
    return SimpleNamespace(returncode=0, stderr="")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.work = self.base / "work"
        self.wd = self.work / "demo"
        self.wd.mkdir(parents=True)
        self.results = self.base / "results"
        self.results.mkdir()
        self.data = self.base / "data"
        (self.data / "demo").mkdir(parents=True)
        (self.data / "demo" / "crystal_ligand.mol2").write_text("autobox")
        (self.wd / "receptor_prep.pdb").write_text("receptor")
        write_sdf(self.wd / "ligands.sdf")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(D, "WORK", self.work))
        stack.enter_context(patch.object(D, "DATA", self.data))
        stack.enter_context(patch.object(R, "WORK", self.work))
        stack.enter_context(patch.object(C, "cost_path", side_effect=lambda stem: self.results / f"{stem}.json"))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def ledger(self, stem):
        return json.loads((self.results / f"{stem}.json").read_text())[0]

    def test_failed_docking_retries_with_changed_workers_and_retains_cost(self):
        def fail_first(cmd, **kwargs):
            if Path(cmd[cmd.index("--ligand") + 1]).stem == "chunk_00":
                return SimpleNamespace(returncode=1, stderr="simulated failure")
            return fake_smina(cmd, **kwargs)
        with patch.object(D, "N_WORKERS", 2), patch.object(D.subprocess, "run", side_effect=fail_first):
            with self.assertRaises(RuntimeError):
                D.dock_target("demo")
        self.assertFalse((self.wd / "poses_top.sdf").exists())
        self.assertFalse(self.ledger("docking_cost")["complete"])
        old_partition = {p.name: p.read_bytes() for p in (self.wd / "chunks").glob("chunk_*.sdf")}
        with patch.object(D, "N_WORKERS", 1), patch.object(D.subprocess, "run", side_effect=fake_smina) as calls:
            D.dock_target("demo")
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(len(C.sdf_ids(self.wd / "poses_top.sdf")), 8)
        self.assertEqual(old_partition, {p.name: p.read_bytes() for p in (self.wd / "chunks").glob("chunk_*.sdf")})
        self.assertEqual(json.loads((self.wd / "chunks/poses_chunk_00.sdf.cost.json").read_text())["attempts"], 2)
        expected = sum(json.loads(p.read_text())["core_seconds"] for p in (self.wd / "chunks").glob("*.cost.json"))
        self.assertAlmostEqual(self.ledger("docking_cost")["core_seconds"], expected, places=3)

    def legacy_outputs(self):
        chunks = D.split_sdf(self.wd / "ligands.sdf", 4, self.wd / "chunks")
        for chunk in chunks:
            chunk.with_name(f"poses_{chunk.stem}.sdf").write_text(chunk.read_text())

    def test_legacy_timings_are_unknown_not_zero(self):
        self.legacy_outputs()
        with patch.object(D, "N_WORKERS", 1), patch.object(D.subprocess, "run") as calls:
            D.dock_target("demo")
        calls.assert_not_called()
        self.assertIsNone(self.ledger("docking_cost")["core_seconds"])
        self.assertEqual(self.ledger("docking_cost")["chunks_without_timing"], 4)

    def test_trusted_legacy_cost_is_preserved(self):
        self.legacy_outputs()
        (self.results / "docking_cost.json").write_text(json.dumps([
            {"target": "demo", "core_seconds": 1234, "cost_source": "reconstructed"}]))
        with patch.object(D, "N_WORKERS", 1):
            D.dock_target("demo")
        self.assertEqual(self.ledger("docking_cost")["core_seconds"], 1234)

    def test_success_exit_without_output_is_failure(self):
        with patch.object(D, "N_WORKERS", 1), patch.object(D.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="")):
            with self.assertRaises(RuntimeError):
                D.dock_target("demo")
        self.assertFalse((self.wd / "poses_top.sdf").exists())

    def test_legacy_rescoring_ledger_is_preserved(self):
        (self.results / "rescore_cost.json").write_text(json.dumps([
            {"target": "demo", "core_seconds": 37, "failures": 0, "n_compounds": 8}]))
        C.stage_cost("rescore_cost", "demo", [float("nan")], complete=False)
        self.assertEqual(self.ledger("rescore_cost")["core_seconds"], 37)

    def test_rescoring_failure_retries_only_missing_function(self):
        write_sdf(self.wd / "poses_top.sdf")
        (self.wd / "scores.csv").write_text("compound_id,vina\n")
        def fail_one(cmd, **kwargs):
            if cmd[cmd.index("--scoring") + 1] == "vina":
                return SimpleNamespace(returncode=1, stderr="simulated failure")
            return fake_smina(cmd, **kwargs)
        with patch.object(R, "N_WORKERS", 1), patch.object(R.subprocess, "run", side_effect=fail_one):
            with self.assertRaises(RuntimeError):
                R.rescore_target("demo")
        self.assertFalse(R.complete_csv(self.wd / "scores.csv", C.sdf_ids(self.wd / "poses_top.sdf")))
        with patch.object(R, "N_WORKERS", 2), patch.object(R.subprocess, "run", side_effect=fake_smina) as calls:
            R.rescore_target("demo")
        self.assertEqual(calls.call_count, 1)
        self.assertTrue(R.complete_csv(self.wd / "scores.csv", C.sdf_ids(self.wd / "poses_top.sdf")))
        self.assertTrue(self.ledger("rescore_cost")["complete"])

    def test_changed_inputs_rejected(self):
        chunks = C.stable_chunks(self.wd / "ligands.sdf", 4, self.wd / "chunks", D.split_sdf, {})
        chunks[0].write_text("corrupt")
        with self.assertRaises(RuntimeError):
            C.stable_chunks(self.wd / "ligands.sdf", 2, self.wd / "chunks", D.split_sdf, {})

    def test_export_after_shards_were_merged(self):
        pd.DataFrame({"compound_id": ["C0"]}).to_csv(self.wd / "library.csv", index=False)
        pd.DataFrame([{"compound_id": "C0", **{sf: -7 for sf in FUNCTIONS}}]).to_csv(self.wd / "scores.csv", index=False)
        for stem in ("docking_cost", "rescore_cost"):
            (self.results / f"{stem}.json").write_text(json.dumps([{"target": "demo", "core_seconds": 100}]))
        out = collect(self.base, ["demo"])
        with tarfile.open(out) as archive:
            names = archive.getnames()
        self.assertIn("results/docking_cost_demo.json", names)
        self.assertIn("results/rescore_cost_demo.json", names)
        self.assertNotIn("results/docking_cost.json", names)


class AnalysisTests(unittest.TestCase):
    def test_subset_costs_ignore_other_targets(self):
        metrics = pd.DataFrame({"target": ["one", "one"], "rule": ["random", "consensus"],
                                "n": [10, 10], "actives": [1, 2], "dock_core_s_per_compound": [10, 10]})
        data = {"costs": {"one": {"docking_cost": 1000, "rescore_cost": 100},
                          "other": {"docking_cost": 999999, "rescore_cost": 100}},
                "gbsa": None, "scored": pd.DataFrame({"target": ["one"] * 100})}
        result = A.cost_model(data, metrics)
        self.assertAlmostEqual(result.iloc[0]["cheap_tier_core_h_shared"], 1100 / 3600, places=3)

    def test_pooled_missing_cost_is_not_silently_ignored(self):
        metrics = pd.DataFrame({"rule": ["random", "random"], "n": [10, 10], "actives": [1, 1],
                                "scaffolds": [2, 2], "active_scaffolds": [1, 1],
                                "total_core_h_standalone": [1., float("nan")]})
        self.assertTrue(math.isnan(A.pooled(metrics).iloc[0]["actives_per_core_h"]))
        metrics["total_core_h_standalone"] = [1., 1.]
        metrics["cost_machine"] = ["laptop", "cluster"]
        self.assertTrue(math.isnan(A.pooled(metrics).iloc[0]["actives_per_core_h"]))


class ValidationTests(unittest.TestCase):
    def test_failed_energy_validation_exits_nonzero(self):
        # Optional heavy dependencies are needed only for this validation test.
        import tests.check_mmgbsa as T
        with contextlib.redirect_stdout(io.StringIO()), patch.object(sys, "argv", ["check_mmgbsa"]), \
             patch.object(T, "load_poses", return_value=[("bad", "")]), \
             patch.object(T.M, "get_pocket", return_value=SimpleNamespace(n_atoms=1, net_charge=0, energy=0)), \
             patch.object(T.M, "score_pose", return_value={"ok": False, "error": "intentional failure"}):
            with self.assertRaises(SystemExit) as raised:
                T.main()
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
