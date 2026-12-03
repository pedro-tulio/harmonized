"""Exercise native ensemble persistence without running MD."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import MDAnalysis as mda
import numpy as np
from numpy.testing import assert_array_equal

from pyadmd.cli.commands import cmd_run
from pyadmd.cli.parser import parse_arguments
from pyadmd.console import ConsoleConfig
from pyadmd.io.checkpoints import file_digest, publish_checkpoint
from pyadmd.io.combinations import inspect_legacy, load_ensemble, publish_ensemble
from pyadmd.io.params import ParameterStorage
from pyadmd.io.state import SystemState
from pyadmd.modes.exciter import ModeExciter


class InitialCombinationTests(unittest.TestCase):
    def test_cli_count_and_selection_are_independent(self):
        base = ["pyadmd", "run", "-src", "OPENMM", "-psf", "a.psf",
                "-pdb", "a.pdb", "-rst", "a.xml"]
        for extra, count, chosen in [
            ([], 10, list(range(1, 11))),
            (["--replicas", "24", "--num-combinations", "24",
              "--run-replicas", "1", "5-7", "12", "15"], 24, [1, 5, 6, 7, 12, 15]),
            (["--num-combinations", "24", "--run-replicas", "13"], 24, [13]),
        ]:
            with patch("sys.argv", base + extra):
                args = parse_arguments()
            self.assertEqual((args.replicas, args.run_replicas), (count, chosen))
        with patch("sys.argv", base + ["--replicas", "13", "--num-combinations", "24"]):
            with self.assertRaises(SystemExit):
                parse_arguments()

    def test_native_relaunch_uses_saved_rows_without_generator_or_writes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            paths = [root / name for name in ("a.psf", "a.pdb", "a.xml")]
            for path in paths:
                path.write_text(path.name)
            console = ConsoleConfig()
            exciter = ModeExciter(console)
            parameters = ParameterStorage(console)
            parameters.param_file = str(root / "pyAdMD_params.json")
            universe = mda.Universe.empty(3, trajectory=True)
            universe.add_TopologyAttr("resnames", ["ALA"])
            universe.add_TopologyAttr("masses", [12., 12., 12.])
            state = SystemState(np.arange(9.).reshape(3, 3), np.zeros((3, 3)), np.eye(3))
            args = SimpleNamespace(
                source="OPENMM", psffile=str(paths[0]), pdbfile=str(paths[1]), rstfile=str(paths[2]),
                modefile=None, strfile=None, replicas=6, run_replicas=[2], validate_combinations=False,
                model="CA", cutoff=None, rtb=False, seed=42, modes="7,8,9", selection="protein",
                subspace_search_modes=None, energy=.125, time=1, no_correc=False, cycle_steps=50,
            )
            def write_modes(*unused, **options):
                folder = inputs / "a_enm"
                folder.mkdir()
                for label, direction in zip((7, 8, 9), np.eye(3)):
                    xyz = " ".join(map(str, direction))
                    (folder / f"a_ca_mode_{label}.xyz").write_text(f"3\nmode\nC {xyz}\nC 0 0 0\nC 0 0 0\n")
            calc = Mock()
            calc.compute_enm.side_effect = write_modes
            def fake_run(replica, start, end):
                (root / f"rep{replica}").mkdir()
            with patch("pyadmd.cli.commands.ensure_charmm_toppar", side_effect=lambda directory: Path(directory).mkdir()), \
                    patch("pyadmd.cli.commands.unzip_file"), \
                    patch("pyadmd.cli.commands.OpenMMRestartReader.read_state", return_value=state), \
                    patch("pyadmd.cli.commands.make_reference_universe", return_value=universe), \
                    patch("pyadmd.cli.commands.SimulationRunner") as runner:
                runner.return_value.run_simulation.side_effect = fake_run
                def launch():
                    with chdir(root):
                        cmd_run(args, console, str(root), str(inputs), calc, exciter, parameters)

                launch()
                runner.return_value.run_simulation.assert_called_once_with(2, 0, 10)
                picked = root / "rep-struct-list/rep2_vector.vec"
                initial = load_ensemble(root)
                base = ["pyadmd", "run", "-src", "OPENMM", "-psf", str(paths[0]),
                        "-pdb", str(paths[1]), "-rst", str(paths[2])]
                with chdir(root):
                    with patch("sys.argv", base):
                        inferred = parse_arguments()
                    self.assertEqual((inferred.replicas, inferred.run_replicas),
                                     (6, list(range(1, 7))))
                    with patch("sys.argv", base + ["--run-replicas", "6"]):
                        self.assertEqual(parse_arguments().run_replicas, [6])
                    with patch("sys.argv", base + ["--replicas", "5"]), self.assertRaises(SystemExit):
                        parse_arguments()
                with chdir(root / "rep2"):
                    publish_checkpoint(10, {}, lambda: Path("checkpoint.chk").write_bytes(b"native"), 2)
                interrupted = root / "rep3"
                interrupted.mkdir()
                with chdir(interrupted):
                    publish_checkpoint(5, {}, lambda: Path("checkpoint.chk").write_bytes(b"native"), 2)
                before = {path.name: (file_digest(path), path.stat().st_mtime_ns)
                          for path in picked.parent.iterdir()}
                with patch.object(exciter, "generate_factors",
                                  side_effect=AssertionError("A second minimization might return different vectors")):
                    runner.return_value.run_simulation.reset_mock()
                    args.run_replicas = [2, 3, 5]
                    launch()
                    runner.return_value.run_simulation.assert_called_once_with(5, 0, 10)
                    calc.compute_enm.assert_called_once()
                    assert_array_equal(load_ensemble(root), initial)
                    self.assertEqual(before, {path.name: (file_digest(path), path.stat().st_mtime_ns)
                                              for path in picked.parent.iterdir()})
                    args.replicas = 5
                    with self.assertRaisesRegex(ValueError, "--run-replicas 5"):
                        launch()
                    args.replicas = 6
                    args.seed = 43
                    with self.assertRaisesRegex(ValueError, "seed"):
                        launch()
                    args.seed = 42
                    args.model = "HEAVY"
                    with self.assertRaisesRegex(ValueError, "model"):
                        launch()
                    args.model = "CA"
                    paths[2].write_text("different state")
                    with self.assertRaisesRegex(ValueError, "input_sha256"):
                        launch()
                    paths[2].write_text(paths[2].name)
                    data = picked.read_bytes()
                    picked.write_bytes(data[:-1]+bytes([data[-1]^1]))
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        launch()
                    picked.write_bytes(data)
                    (picked.parent / "ensemble.json").unlink()
                    with self.assertRaisesRegex(ValueError, "Missing ensemble manifest"):
                        launch()

    def test_legacy_inspection_detects_replica_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "rep-struct-list"
            directory.mkdir()
            (directory/"factors.csv").write_text("Combination,Mode 7\n1,1.0\n2,-1.0\n")
            universe = mda.Universe.empty(3, trajectory=True)
            vec = directory/"rep1_vector.vec"
            ModeExciter(ConsoleConfig())._write_vector(np.ones((3,3)), str(vec), universe)
            second = directory / "rep2_vector.vec"
            ModeExciter(ConsoleConfig())._write_vector(-np.ones((3, 3)), str(second), universe)
            rep = root/"rep1"
            rep.mkdir()
            pff = rep/"pff_vector.vec"
            pff.write_bytes(vec.read_bytes())
            before = pff.stat().st_mtime_ns
            self.assertEqual(inspect_legacy(root, 2, [7]), {
                "archived_identity_verified": {"rep1_vector.vec": file_digest(pff)},
                "current_integrity_only": {"rep2_vector.vec": file_digest(second)},
            })
            self.assertEqual(pff.stat().st_mtime_ns, before)
            pff.write_bytes(bytes(len(pff.read_bytes())))
            with self.assertRaisesRegex(ValueError, "replica provenance"):
                inspect_legacy(root, 2, [7])


    def test_ensemble_is_validated_before_any_manifest_is_published(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            dependency = inputs / "source.xyz"
            dependency.write_text("mode source")
            universe = mda.Universe.empty(2, trajectory=True)
            exciter = ModeExciter(ConsoleConfig())
            metadata = {"count": 2, "modes": [7], "seed": 42, "model": "ca",
                        "atom_indices": [0], "atom_count": 2}
            vectors = np.array([[[1., 0., 0.]], [[-1., 0., 0.]]])
            def generate(count, dimension, cwd, modes, *args, **kwargs):
                exciter._write_factors_csv(np.array([[1.], [-1.]]), modes, cwd)
                return vectors
            combine = exciter.combine_modes
            def corrupt(count, values, cwd, *args, **kwargs):
                combine(count, values, cwd, *args, **kwargs)
                vector = Path(cwd) / "rep-struct-list/rep2_vector.vec"
                vector.write_bytes(b"partial")

            def publish():
                return publish_ensemble(root, exciter, universe, metadata, np.zeros((2, 3)),
                                        [dependency], "source")

            with patch.object(exciter, "generate_factors", side_effect=generate):
                with patch.object(exciter, "combine_modes", side_effect=corrupt):
                    with self.assertRaisesRegex(ValueError, "file length"):
                        publish()
                self.assertIsNone(load_ensemble(root))
                self.assertFalse((root / "rep-struct-list").exists())
                with patch("pyadmd.io.combinations.Path.rename", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        publish()
                self.assertIsNone(load_ensemble(root))
                self.assertFalse((root / "rep-struct-list").exists())
                assert_array_equal(publish(), vectors)
                stored = root / "rep-struct-list/rep2_vector.vec"
                before = file_digest(stored), stored.stat().st_mtime_ns
                with self.assertRaisesRegex(ValueError, "will not be regenerated"):
                    publish()
                self.assertEqual(before, (file_digest(stored), stored.stat().st_mtime_ns))
