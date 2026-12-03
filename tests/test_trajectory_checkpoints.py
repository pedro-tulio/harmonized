"""File-format, periodic geometry, and fake-engine replica tests."""

from contextlib import chdir
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import MDAnalysis as mda
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import openmm as mm
from openmm import app, unit

from pyadmd.cli.parser import parse_arguments
from pyadmd.io.checkpoints import (journal_offsets, latest_checkpoint, load_checkpoint_manifest,
                                    publish_checkpoint, restore_journals)
from pyadmd.console import ConsoleConfig
from pyadmd.io.dcd import (_count_dcd_frames, clean_dcd_prefix, find_last_completed_cycle,
                           replica_dcd_inputs, replica_dcd_segments)
from pyadmd.io.state import SystemState
from pyadmd.simulation.engine import OpenMMSimulationEngine
from pyadmd.io.trajectory import MolecularOutput
import test_q_rotation_integration as fixtures
from test_q_rotation_integration import COORDS, MODES, rigid_rotation


BOX = np.array([[3., 0., 0.], [.4, 3., 0.], [-.2, .3, 3.]])
POSITIONS = np.vstack((COORDS, [[1., .2, .1], [9., 0., 0.]])) * .1
DIRECTION = np.vstack((MODES[0], np.zeros((2, 3))))


class TrajectoryCheckpointTests(unittest.TestCase):
    def runner(self, directory, **options):
        runner = fixtures.RotationTrackingTests().configured_runner(0., 0., POSITIONS * 10.)
        runner.cwd = directory
        runner.args.no_correc = False
        runner.args.fixed = True
        runner.args.recalc = False
        runner.args.recalc_method = "random"
        runner.mode_exciter.excite.side_effect = lambda q, energy, masses: q.copy()
        del runner._save_cycle_state
        del runner._checkpoint_time_ps
        for name, value in options.items():
            setattr(runner.args, name, value)
        atoms = list(runner._psf_omm.topology.atoms())
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 4)):
            runner._psf_omm.topology.addBond(atoms[a], atoms[b])
        # Include the terminal atom by connectivity even when outside the seed selection.
        runner._ref_universe.select_atoms.return_value.ix = np.arange(4)
        return runner

    def engine(self, frames, *, interrupt=None):
        engine = Mock()
        engine.get_state.return_value = (POSITIONS.copy(), np.zeros_like(POSITIONS), BOX.copy())
        current = engine.simulation.context.getState.return_value

        def update(loop, frame):
            engine.simulation.currentStep = 50 * loop
            current.getTime.return_value = (loop * .1) * unit.picosecond
            current.getPositions.return_value = frame * unit.nanometer

        def cycle(steps, *, rep, loop):
            self.assertEqual(steps, 50)
            if loop == interrupt:
                raise InterruptedError("fake interruption")
            frame = frames(loop)
            update(loop, frame)
            return frame, np.zeros_like(frame), BOX.copy()

        def save(path):
            Path(path).write_text(str(engine.simulation.currentStep // 50))

        def load(path):
            loop = int(Path(path).read_text())
            update(loop, frames(loop))

        engine.run_cycle.side_effect = cycle
        engine.save_checkpoint.side_effect = save
        engine.load_checkpoint.side_effect = load
        return engine

    def run_replica(self, runner, engine, begin, end):
        with chdir(runner.cwd), patch(
            "pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine,
        ) as engine_cls, patch(
            "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=DIRECTION,
        ), patch("pyadmd.simulation.runner.shutil.copy"), patch("pyadmd.simulation.runner.print", create=True):
            runner.run_simulation(1, begin, end)
        self.assertFalse(engine_cls.call_args.kwargs["attach_main_dcd"])
        self.assertFalse(engine_cls.call_args.kwargs["attach_checkpoint_reporter"])
        engine.simulation.context.setPositions.assert_not_called()
        engine.simulation.context.setVelocities.assert_not_called()
        engine.simulation.context.setPeriodicBoxVectors.assert_not_called()

    def test_cli_defaults_and_intervals(self):
        base = ["pyadmd", "run", "-src", "OPENMM", "-psf", "sys.psf",
                "-pdb", "sys.pdb", "-rst", "state.xml", "-m", "HEAVY"]
        with patch("sys.argv", base):
            args = parse_arguments()
        self.assertFalse(args.no_full_dcd)
        self.assertFalse(args.molecular_dcd)
        self.assertEqual((args.full_dcd_interval_cycles, args.molecular_dcd_interval_cycles,
                          args.checkpoint_interval_cycles, args.checkpoint_retention), (1, 1, 100, 2))
        with patch("sys.argv", base + ["--no-full-dcd", "--molecular-dcd",
                                       "--molecular-dcd-interval-cycles", "3"]):
            args = parse_arguments()
        self.assertTrue(args.no_full_dcd)
        self.assertTrue(args.molecular_dcd)
        self.assertEqual(args.molecular_dcd_interval_cycles, 3)

    def test_enm_cutoff_is_sealed_in_checkpoint(self):
        base = ["pyadmd", "run", "-src", "OPENMM", "-psf", "sys.psf",
                "-pdb", "sys.pdb", "-rst", "state.xml", "-m", "CA", "-c", "8"]
        with patch("sys.argv", base):
            self.assertEqual(parse_arguments().cutoff, 8.)
        with TemporaryDirectory() as directory:
            root = Path(directory) / "rep1"
            frame = lambda _: POSITIONS
            self.run_replica(self.runner(directory, cutoff=8.), self.engine(frame), 0, 1)
            metadata = load_checkpoint_manifest(latest_checkpoint(root))
            self.assertEqual(metadata["settings"]["parameters"]["cutoff"], 8.)
            with self.assertRaisesRegex(ValueError, "Checkpoint parameters differ"):
                self.run_replica(self.runner(directory, cutoff=9.), self.engine(frame), 1, 2)
            self.run_replica(self.runner(directory, cutoff=8.), self.engine(frame), 1, 2)

    def test_default_full_dcd_matches_baseline_reporter(self):
        with TemporaryDirectory() as directory, chdir(directory):
            runner = self.runner(directory)
            frame = lambda loop: POSITIONS + [loop * .02, 0., 0.]
            self.run_replica(runner, self.engine(frame), 0, 4)
            topology = runner._psf_omm.topology
            reporter = app.DCDReporter("baseline.dcd", 50, enforcePeriodicBox=False)
            simulation = Mock(topology=topology)
            simulation.integrator.getStepSize.return_value = .002 * unit.picosecond
            for loop in range(1, 5):
                state = Mock()
                state.getPositions.return_value = frame(loop) * unit.nanometer
                state.getPeriodicBoxVectors.return_value = BOX * unit.nanometer
                reporter.report(simulation, state)
            # The first 100 bytes include the timing and periodic capabilities.
            # The writer adds a timestamp in the comment following that header.
            old, new = Path("baseline.dcd").read_bytes(), Path("rep1/rep1.dcd").read_bytes()
            self.assertEqual(old[:100], new[:100])
            self.assertEqual(old[276:], new[276:])
            self.assertEqual(_count_dcd_frames("rep1/rep1.dcd"), 4)
            self.assertFalse(Path("rep1/rep1_molecule.dcd").exists())
            self.assertFalse(Path("rep1/biomolecule_initial.pdb").exists())

    def test_independent_intervals_and_full_disable(self):
        for disabled in (False, True):
            with self.subTest(disabled=disabled), TemporaryDirectory() as directory:
                root = Path(directory) / "rep1"
                runner = self.runner(directory, no_full_dcd=disabled, full_dcd_interval_cycles=2,
                                     molecular_dcd=True, molecular_dcd_interval_cycles=3)
                self.run_replica(runner, self.engine(lambda loop: POSITIONS.copy()), 0, 7)
                self.assertEqual(_count_dcd_frames(root / "rep1.dcd"), 0 if disabled else 3)
                self.assertEqual(_count_dcd_frames(root / "rep1_molecule.dcd"), 2)
                u = mda.Universe(str(root / "biomolecule_initial.pdb"), str(root / "rep1_molecule.dcd"))
                self.assertEqual(u.atoms.names.tolist(), ["A0", "A1", "A2", "A3", "A4"])
                self.assertIsNone(u.trajectory.ts.dimensions)
                assert_allclose(u.atoms.positions, POSITIONS[:5] * 10., atol=1e-6)

    def test_molecular_selection_keeps_caps_and_source_order_after_leading_solvent(self):
        topology = app.Topology()
        chain = topology.addChain()
        water = topology.addResidue("HOH", chain)
        topology.addAtom("OW", app.element.oxygen, water)
        ala = topology.addResidue("ALA", chain)
        ca = topology.addAtom("CA", app.element.carbon, ala)
        nitrogen = topology.addAtom("N", app.element.nitrogen, ala)
        oxygen = topology.addAtom("O", app.element.oxygen, ala)
        cap = topology.addResidue("NME", chain)
        methyl = topology.addAtom("CH3", app.element.carbon, cap)
        hydrogen = topology.addAtom("HH3", app.element.hydrogen, cap)
        ion = topology.addResidue("SOD", chain)
        topology.addAtom("NA", app.element.sodium, ion)
        for a, b in ((ca, nitrogen), (ca, oxygen), (oxygen, methyl), (methyl, hydrogen)):
            topology.addBond(a, b)
        molecule = MolecularOutput(topology, [nitrogen.index, ca.index, oxygen.index])
        assert_array_equal(molecule.indices, [1, 2, 3, 4, 5])
        self.assertEqual([atom.name for atom in molecule.topology.atoms()],
                         ["CA", "N", "O", "CH3", "HH3"])
        self.assertEqual(molecule.heavy, [0, 1, 2, 3])

    def test_alignment_handles_triclinic_wrapping_and_keeps_internal_deformation(self):
        with TemporaryDirectory() as directory, chdir(directory):
            runner = self.runner(directory)
            molecule = MolecularOutput(runner._psf_omm.topology, np.arange(4))
            molecule.initialize(POSITIONS, BOX)
            rotated = POSITIONS @ rigid_rotation([1., 3., 2.], 137.) + [2.95, 3.4, .02]
            frac = rotated @ np.linalg.inv(BOX)
            wrapped = (frac - np.floor(frac)) @ BOX
            copy = wrapped.copy()
            assert_allclose(molecule.aligned(wrapped, BOX), POSITIONS[:5], atol=2e-6)
            assert_array_equal(wrapped, copy)
            deformed = rotated.copy()
            deformed[1] += [.025, -.015, .01]
            frac = deformed @ np.linalg.inv(BOX)
            aligned = molecule.aligned((frac - np.floor(frac)) @ BOX, BOX)
            distance_matrix = lambda x: np.linalg.norm(x[:, None] - x[None, :], axis=-1)
            assert_allclose(distance_matrix(aligned), distance_matrix(deformed[:5]), atol=2e-6)
            self.assertFalse(np.allclose(aligned, POSITIONS[:5]))
            line = np.column_stack((np.arange(6) * .1, np.zeros((6, 2))))
            with self.assertRaisesRegex(ValueError, "geometry rank"):
                molecule.aligned(line, BOX)

    def test_checkpoint_schedule_and_retention(self):
        with TemporaryDirectory() as directory:
            runner = self.runner(directory, checkpoint_retention=3)
            engine = self.engine(lambda loop: POSITIONS)
            self.run_replica(runner, engine, 0, 203)
            root = Path(directory) / "rep1"
            bundles = sorted((root / "checkpoints").glob("cycle-*"))
            states = [load_checkpoint_manifest(path) for path in bundles]
            self.assertEqual([state["cycle"] for state in states], [100, 200, 203])
            self.assertEqual([state["time_ps"] for state in states], [10., 20., 20.3])
            self.assertEqual(engine.save_checkpoint.call_count, 3)
            self.assertEqual(find_last_completed_cycle(root), 203)
            self.assertEqual(_count_dcd_frames(root / "rep1.dcd"), 203)

    def test_random_enm_generator_round_trip(self):
        before = np.random.get_state()
        try:
            with TemporaryDirectory() as directory, chdir(directory):
                runner = self.runner(directory)
                np.random.seed(914)
                np.random.normal(size=3)  # Leave the cached Gaussian populated.
                runner._save_enm_rng()
                expected = np.random.normal(size=9)
                np.random.seed(771)
                runner._restore_enm_rng()
                assert_array_equal(np.random.normal(size=9), expected)
        finally:
            np.random.set_state(before)

    def test_interrupted_save_never_replaces_previous_bundle(self):
        with TemporaryDirectory() as directory, chdir(directory):
            def save():
                Path("checkpoint.chk").write_bytes(b"native")

            def fail():
                save()
                raise InterruptedError()

            publish_checkpoint(100, {}, save, 2)
            with self.assertRaises(InterruptedError):
                publish_checkpoint(200, {}, fail, 2)
            self.assertEqual(find_last_completed_cycle("."), 100)
            publish_checkpoint(200, {}, save, 2)
            publish_checkpoint(201, {}, save, 2)
            self.assertEqual([path.name for path in sorted(Path("checkpoints").iterdir())],
                             ["cycle-000000000200", "cycle-000000000201"])

    def test_resume_uses_fixed_reference_and_excludes_speculative_dcd_tail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "rep1"
            options = dict(molecular_dcd=True, checkpoint_interval_cycles=2)
            runner = self.runner(directory, **options)

            def frame(loop):
                return POSITIONS @ rigid_rotation([1., 2., 3.], 12. * loop) + .1 * loop

            with self.assertRaises(InterruptedError):
                self.run_replica(runner, self.engine(frame, interrupt=4), 0, 5)
            # Emulate OpenMM updating NSET then stopping partway through the frame.
            originals = [root / name for name in ("rep1.dcd", "rep1_molecule.dcd")]
            for path in originals:
                with path.open("r+b") as stream:
                    stream.seek(8)
                    stream.write(struct.pack("<i", 4))
                    stream.seek(0, 2)
                    stream.write(b"partial frame")
            first, first_molecule = (path.read_bytes() for path in originals)
            pdb = (root / "biomolecule_initial.pdb").read_bytes()
            self.assertEqual(_count_dcd_frames(root / "rep1.dcd"), 4)
            self.assertEqual(find_last_completed_cycle(root), 2)
            resumed = self.runner(directory, **options)
            engine = self.engine(frame)
            self.run_replica(resumed, engine, 2, 5)
            engine.load_checkpoint.assert_called_once()
            self.assertEqual((root / "rep1.dcd").read_bytes(), first)
            self.assertEqual((root / "rep1_molecule.dcd").read_bytes(), first_molecule)
            self.assertEqual((root / "biomolecule_initial.pdb").read_bytes(), pdb)
            assert_array_equal(resumed._cntrl_vec, DIRECTION)
            manifest = load_checkpoint_manifest(latest_checkpoint(root))
            full = [seg for seg in manifest["trajectories"] if seg["kind"] == "full"]
            self.assertEqual([(s["first_cycle"], s["frames"]) for s in full], [(1, 2), (3, 3)])
            u = mda.Universe.empty(6)
            u.load_new(replica_dcd_inputs(root, 1), format="DCD")
            assert_allclose([ts.positions.copy() for ts in u.trajectory],
                            [frame(loop) * 10. for loop in range(1, 6)], atol=2e-6)
            for kind in ("full", "molecular"):
                segments = replica_dcd_segments(root, 1, kind)
                self.assertEqual([_count_dcd_frames(path) for path, _, _ in segments], [2, 3])
                self.assertEqual(segments[0][0].parent.name, "validated-dcd")
                loader = latest_checkpoint(root) / f"load-{kind}.vmd.tcl"
                self.assertIn('first 0 last 1', loader.read_text())
                self.assertIn('first 0 last 2', loader.read_text())

            reference = (root / "biomolecule_initial.npy").read_bytes()
            again = self.runner(directory, **options)
            self.run_replica(again, self.engine(frame), 5, 7)
            self.assertEqual((root / "biomolecule_initial.pdb").read_bytes(), pdb)
            self.assertEqual((root / "biomolecule_initial.npy").read_bytes(), reference)
            self.assertEqual((root / "rep1.dcd").read_bytes(), first)
            self.assertEqual(len(list((root / "validated-dcd").glob("*.dcd"))), 2)
            for kind in ("full", "molecular"):
                segments = replica_dcd_segments(root, 1, kind)
                self.assertEqual([_count_dcd_frames(path) for path, _, _ in segments], [2, 3, 2])
            aligned = mda.Universe(str(root / "biomolecule_initial.pdb"),
                                   str(root / "rep1_molecule.segment-0001.dcd"))
            for ts in aligned.trajectory:
                assert_allclose(ts.positions, POSITIONS[:5] * 10., atol=2e-6)


    def test_journal_rollback_with_and_without_offsets(self):
        journals = {"rotation.csv": (2, 0, True),
                    "state.log": (100, 0, True),
                    "energies.log": (2, 1, False),
                    "candidates.csv": (2, 1, True)}
        committed = {
            "rotation.csv": b"cycle,event\n1,below_threshold\n2,reoriented\n",
            "state.log": b'#"Step","Time"\n50,0.1\n100,0.2\n',
            "energies.log": b" REP STEP POTENTIAL\n 1 1 3.0\n 1 2 4.0\n",
        }
        speculative = {
            "rotation.csv": b"3,below_threshold\n4,partial",
            "state.log": b"150,0.3\n",
            "energies.log": b" 1 3 2.0\n",
            "candidates.csv": b"replica,cycle,tracked_label\n1,3,7\n1,3,8\n",
        }
        for use_offsets in (False, True):
            with self.subTest(use_offsets=use_offsets), TemporaryDirectory() as directory, chdir(directory):
                for name, contents in committed.items():
                    Path(name).write_bytes(contents)
                offsets = journal_offsets(journals) if use_offsets else None
                for name, contents in speculative.items():
                    with Path(name).open("ab") as stream:
                        stream.write(contents)
                restore_journals(journals, offsets)
                restore_journals(journals, offsets)
                for name, contents in committed.items():
                    self.assertEqual(Path(name).read_bytes(), contents)
                if use_offsets:
                    self.assertFalse(Path("candidates.csv").exists())
                else:
                    self.assertEqual(Path("candidates.csv").read_bytes(), b"replica,cycle,tracked_label\n")

    def test_interrupted_prefix_publication_preserves_original(self):
        with TemporaryDirectory() as directory:
            runner = self.runner(directory)
            self.run_replica(runner, self.engine(lambda _: POSITIONS), 0, 3)
            path = Path(directory) / "rep1" / "rep1.dcd"
            previous = path.read_bytes()
            with patch("pyadmd.io.dcd.os.replace", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    clean_dcd_prefix(path, 2)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list((path.parent / "validated-dcd").iterdir()), [])
            clean = clean_dcd_prefix(path, 2)
            self.assertEqual(_count_dcd_frames(clean), 2)
            self.assertEqual(path.read_bytes(), previous)

    def test_invalid_initial_pdb_is_rejected(self):
        with TemporaryDirectory() as directory, chdir(directory):
            runner = self.runner(directory)
            molecule = MolecularOutput(runner._psf_omm.topology, np.arange(4))
            Path("biomolecule_initial.pdb").touch()
            with self.assertRaisesRegex(ValueError, "Invalid initial biomolecule PDB.*empty file"):
                molecule.initialize(POSITIONS, BOX)
            self.assertEqual(Path("biomolecule_initial.pdb").stat().st_size, 0)

    def test_real_native_checkpoint_round_trip_without_integration(self):
        with TemporaryDirectory() as directory, chdir(directory):
            runner = self.runner(directory)
            system = mm.System()
            for _ in POSITIONS:
                system.addParticle(12.0)
            force = mm.CustomExternalForce("marker*x")
            force.addGlobalParameter("marker", 0.0)
            force.addParticle(0, [])
            system.addForce(force)
            velocities = np.arange(POSITIONS.size).reshape(POSITIONS.shape) * .01

            def engine(rep):
                return OpenMMSimulationEngine(
                    ConsoleConfig(), runner._psf_omm, system, 300., platform_name="cpu",
                    n_threads=1, rep_num=rep, attach_main_dcd=False,
                    attach_checkpoint_reporter=False,
                )

            first = engine(1)
            first.initialize_state(SystemState(POSITIONS, np.zeros_like(velocities), BOX))
            first.set_velocities(velocities)
            first.simulation.currentStep = 150
            first.simulation.context.setTime(.3 * unit.picosecond)
            first.simulation.context.setParameter("marker", 7.25)
            first.save_checkpoint("native.chk")
            first.close()
            del first

            resumed = engine(2)
            resumed.load_checkpoint("native.chk")
            self.assertIsInstance(resumed.simulation.integrator, mm.NoseHooverIntegrator)
            pos, vel, box = resumed.get_state()
            assert_array_equal(pos, POSITIONS)
            assert_array_equal(vel, velocities)
            assert_array_equal(box, BOX)
            self.assertEqual(resumed.simulation.currentStep, 150)
            self.assertEqual(resumed.simulation.context.getState().getTime(), .3 * unit.picosecond)
            self.assertEqual(resumed.simulation.context.getParameter("marker"), 7.25)
            resumed.close()
