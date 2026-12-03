"""Algebraic and runner tests for event-driven Q tracking, without OpenMM."""

from contextlib import chdir
import csv
import json
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from openmm import app, unit
from numpy.testing import assert_allclose, assert_array_equal

from pyadmd.cli.parser import parse_arguments
from pyadmd.console import ConsoleConfig
from pyadmd.constants import AKMA_VEL_TO_NM_PS
from pyadmd.geometry import _kabsch_align
from pyadmd.io.checkpoints import latest_checkpoint
from pyadmd.io.params import ParameterStorage
from pyadmd.io.state import SystemState
from pyadmd.modes.diversity import (
    IndeterminateReservoirError, _basis, harmonize_with_diversity,
)
from pyadmd.modes.q_rotation import QRotationTracker
from pyadmd.modes.subspace import (
    IndeterminateAlignmentError, harmonize_and_transport, kabsch_rotation,
)
from pyadmd.simulation.runner import SimulationRunner


COORDS = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
MASSES = np.array([12., 14., 16., 31.])
MODES = np.eye(12)[:3].reshape(3, 4, 3)
STIFFNESS = np.diag([1., 2., 3.])
ENERGY = 0.125


def rigid_rotation(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.deg2rad(degrees)
    return np.eye(3) + np.sin(angle) * cross + (1. - np.cos(angle)) * (cross @ cross)


def projected_rms(displacement_weighted, q_md):
    return np.abs(np.sum(displacement_weighted * q_md)) / np.sqrt(MASSES.sum())


def aligned_displacements(current, previous, gate_ref, angular_ref):
    """Test-only proposal. Return both weighted residuals in current MD axes."""
    weights = np.sqrt(MASSES[:, None])
    aligned_gate, r_gate = _kabsch_align(current, gate_ref, MASSES)
    aligned_current, r_angular = _kabsch_align(current, angular_ref, MASSES)
    aligned_previous, _ = _kabsch_align(previous, angular_ref, MASSES)
    gate = ((aligned_gate - gate_ref) * weights) @ r_gate.T
    mean = 0.5 * (aligned_current + aligned_previous)
    angular = ((mean - angular_ref) * weights) @ r_angular.T
    return gate, angular


class RotationTrackingTests(unittest.TestCase):
    def test_threshold_tracks_successive_rotations_without_accumulating_q(self):
        tracker = QRotationTracker.from_frame(COORDS, MODES[0])
        r3 = rigid_rotation([0., 0., 1.], 3.)
        r7 = rigid_rotation([0., 0., 1.], 7.)
        r2 = r7 @ rigid_rotation([1., 0., 0.], 2.)
        r8 = r7 @ rigid_rotation([1., 0., 0.], 8.)
        for orientation, expected_angle, fired in ((r3, 3., False), (r7, 7., True),
                                                   (r2, 2., False), (r8, 8., True)):
            current, angle, rmsd = tracker.measure(COORDS @ orientation + 2.)
            self.assertAlmostEqual(angle, expected_angle)
            self.assertAlmostEqual(rmsd, 0.)
            self.assertEqual(angle > 5., fired)
            if fired:
                tracker.applied = current
                assert_allclose(tracker.q_reference @ current, MODES[0] @ orientation, atol=1e-12)
        assert_array_equal(tracker.q_reference, MODES[0])
        assert_array_equal(tracker.reference_ang, COORDS - COORDS.mean(axis=0))

    def test_translation_expansion_and_shear_separate_rmsd_and_angle(self):
        x = np.array([[i, j, k] for i in (-8., 8.) for j in (-6., 6.) for k in (-4., 4.)])
        tracker = QRotationTracker.from_frame(x, x / np.linalg.norm(x))
        _, angle, rmsd = tracker.measure(x + [3., 4., 5.])
        self.assertAlmostEqual(angle, 0.)
        self.assertAlmostEqual(rmsd, 0.)
        _, angle, rmsd = tracker.measure(x * 1.1)
        self.assertAlmostEqual(angle, 0.)
        self.assertGreater(rmsd, 1.)
        shear = x @ np.array([[1., .25, 0.], [0., 1., 0.], [0., 0., 1.]])
        _, angle, rmsd = tracker.measure(shear)
        self.assertGreater(angle, 5.)
        self.assertAlmostEqual(angle, 9.0903, places=4)
        self.assertGreater(rmsd, 1.2)

    def test_cli_tracking_defaults_and_validates_angle_and_method(self):
        base = ["pyadmd", "run", "-src", "OPENMM", "-psf", "sys.psf",
                "-pdb", "sys.pdb", "-rst", "state.xml", "-m", "HEAVY"]
        harmonized = ["-r", "--recalc-method", "harmonized"]
        disabled = ["--no-q-rotation-tracking"]
        cases = [
            ([], None), (["-r", "--recalc-method", "random"], None),
            (harmonized, 5.), (harmonized + disabled, None),
            (harmonized + ["--fixed"], None), (harmonized + ["--no-correc"], None),
        ]
        cases.extend((harmonized + ["--q-rotation-threshold", str(value)], value)
                     for value in (1., 5., 10.))
        for options, expected in cases:
            with self.subTest(options=options), patch.object(sys, "argv", base + options):
                args = parse_arguments()
                self.assertEqual(args.q_rotation_threshold, expected)
                self.assertIs(args.q_rotation_tracking, expected is not None)
                self.assertIs(args.no_q_rotation_tracking, disabled[0] in options)
                with TemporaryDirectory() as directory, patch("builtins.print"):
                    storage = ParameterStorage(ConsoleConfig())
                    storage.param_file = str(Path(directory) / "pyAdMD_params.json")
                    storage.save_parameters(args, None, [7], 1, directory)
                    restored = storage.load_parameters()["args"]
                self.assertEqual(restored.q_rotation_threshold, expected)
                self.assertIs(restored.q_rotation_tracking, expected is not None)
                self.assertIs(restored.no_q_rotation_tracking, disabled[0] in options)

        invalid = [["--q-rotation-threshold", "5"],
                   harmonized + ["--fixed", "--q-rotation-threshold", "5"],
                   harmonized + disabled + ["--q-rotation-threshold", "5"]]
        invalid.extend(harmonized + ["--q-rotation-threshold", value]
                       for value in ("0", "-1", "nan", "180"))
        for options in invalid:
            with self.subTest(options=options), patch.object(sys, "argv", base + options), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as raised:
                    parse_arguments()
                self.assertEqual(raised.exception.code, 2)

    def test_configured_threshold_controls_rotation_event(self):
        coords = np.vstack((COORDS, np.zeros((2, 3))))
        frame = coords @ rigid_rotation([1., 2., 3.], 6.) * .1
        for threshold, expected in ((1., True), (5., True), (10., False)):
            with self.subTest(threshold=threshold), TemporaryDirectory() as directory, chdir(directory):
                runner = self.configured_runner(0., 0., coords, threshold=threshold)
                runner._q_rotation_anchor_ix = runner._q_rotation_anchor_indices()
                runner._q_rotation_excitation_ix = np.arange(4)
                runner._q_rotation = QRotationTracker.from_frame(COORDS, MODES[0])
                runner._curr_pos_nm = frame
                runner._cntrl_vec = np.vstack((MODES[0], np.zeros((2, 3))))
                runner._exc_vel_akma = runner._excite_control_vector(
                    runner._cntrl_vec, ENERGY, runner.sys_mass,
                )
                self.assertIs(runner._update_q_rotation(1, MASSES), expected)
                np.testing.assert_allclose(
                    .5 * np.sum(runner.sys_mass[:, None] * runner._exc_vel_akma**2), ENERGY,
                )

    def test_tracking_checkpoint_round_trip_preserves_pending_angle(self):
        coords = np.vstack((COORDS, [[9., 0., 0.], [0., 9., 0.]]))
        q_initial = np.vstack((MODES[0] + .21 * MODES[1], np.zeros((2, 3)))).astype(np.float32)
        q_unit = q_initial.astype(float) / np.linalg.norm(q_initial.astype(float))
        rotations = [rigid_rotation([1., 2., 3.], angle) for angle in (7., 10., 13.)]
        frames = [coords @ rotation * .1 for rotation in rotations]
        box = np.eye(3) * 5.
        zeros = np.zeros_like(coords)

        for alpha, beta in ((0., 0.), (.5, .1)):
            with self.subTest(alpha=alpha, beta=beta), TemporaryDirectory() as directory, chdir(directory):
                first = self.configured_runner(alpha, beta, coords)
                resumed = self.configured_runner(alpha, beta, coords)
                for runner in (first, resumed):
                    runner.cwd = directory
                    del runner._save_cycle_state  # Exercise the real checkpoint metadata and arrays.
                    del runner._checkpoint_time_ps

                first_engine, resumed_engine = Mock(), Mock()
                first_engine.run_cycle.side_effect = [(frame, zeros, box) for frame in frames[:2]]
                first_engine.simulation.context.getState.return_value.getTime.return_value = .2 * unit.picosecond
                first_engine.save_checkpoint.side_effect = lambda path: Path(path).write_bytes(b"at cycle 2")
                resumed_engine.run_cycle.return_value = frames[2], zeros, box
                resumed_engine.save_checkpoint.side_effect = lambda path: Path(path).write_bytes(b"at cycle 3")
                resumed_engine.simulation.currentStep = 2 * resumed.args.n_steps
                context_state = resumed_engine.simulation.context.getState.return_value
                context_state.getTime.return_value = .2 * unit.picosecond
                context_state.getPositions.return_value = unit.Quantity(frames[1], unit.nanometer)

                with patch("pyadmd.simulation.runner.OpenMMSimulationEngine",
                           side_effect=[first_engine, resumed_engine]) as engine_cls, patch(
                    "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=q_initial,
                ), patch("pyadmd.simulation.runner.shutil.copy"), patch("builtins.print"):
                    first.run_simulation(1, 0, 2)
                    assert_allclose(first._cntrl_vec, q_unit @ rotations[0], atol=1e-12)
                    bundle = latest_checkpoint(".").resolve()
                    metadata_path = bundle / "correction_state.json"
                    saved = json.loads(metadata_path.read_bytes())
                    self.assertIs(saved["q_rotation"]["enabled"], True)
                    self.assertEqual(saved["q_rotation"]["threshold_deg"], 5.)
                    legacy = {key: value for key, value in saved.items() if key != "q_rotation"}
                    with self.assertRaisesRegex(ValueError, "checkpoint has no Q rotation tracking state"):
                        resumed._load_q_rotation_state(legacy)
                    resumed.args.q_rotation_threshold = 0.  # Opt-in prototype parameter file.
                    with self.assertRaisesRegex(ValueError, "checkpoint has no Q rotation tracking state"):
                        resumed._load_q_rotation_state(legacy)
                    del resumed.args.q_rotation_threshold
                    resumed.args.no_q_rotation_tracking = True
                    with self.assertRaisesRegex(ValueError, "Checkpoint parameters differ"):
                        resumed.run_simulation(1, 2, 3)
                    del resumed.args.no_q_rotation_tracking
                    resumed.args.q_rotation_threshold = 10.
                    with self.assertRaisesRegex(ValueError, "Checkpoint parameters differ"):
                        resumed.run_simulation(1, 2, 3)
                    del resumed.args.q_rotation_threshold
                    tracker_path = bundle / "_state_q_rotation.npz"
                    original = tracker_path.read_bytes()
                    tracker_path.write_bytes(b"invalid tracker")
                    with self.assertRaisesRegex(ValueError, "integrity check failed for _state_q_rotation"):
                        resumed.run_simulation(1, 2, 3)
                    engine_cls.assert_called_once()  # Reject before rebuilding the engine.
                    tracker_path.write_bytes(original)
                    resumed.run_simulation(1, 2, 3)

                resumed_engine.load_checkpoint.assert_called_once_with(str(bundle / "checkpoint.chk"))
                assert_allclose(resumed._cntrl_vec, q_unit @ rotations[2], atol=1e-12)
                assert_allclose(resumed._q_rotation.applied, rotations[2], atol=1e-12)
                assert_allclose(resumed._enm_basis_ref_pos_nm, coords * .1)
                assert_allclose(resumed._align_ref_pos_nm, coords * .1)
                with open("q_rotation.csv", newline="") as stream:
                    logs = list(csv.DictReader(stream))
                self.assertEqual([row["cycle"] for row in logs], ["1", "2", "3"])
                self.assertEqual([row["event"] for row in logs],
                                 ["reoriented", "below_threshold", "reoriented"])
                assert_allclose([float(row["angle_deg"]) for row in logs], [7., 3., 6.])

    def test_exact_threshold_does_not_reorient(self):
        coords = np.vstack((COORDS, np.zeros((2, 3))))
        runner = self.configured_runner(0., 0., coords, threshold=5.)
        runner._q_rotation_anchor_ix = runner._q_rotation_anchor_indices()
        runner._q_rotation_excitation_ix = np.arange(4)
        runner._q_rotation = QRotationTracker.from_frame(COORDS, MODES[0])
        direction = np.vstack((MODES[0], np.zeros((2, 3))))
        runner._cntrl_vec = direction.copy()
        runner._exc_vel_akma = runner._excite_control_vector(direction, ENERGY, runner.sys_mass)
        runner._curr_pos_nm = coords @ rigid_rotation([1., 2., 3.], 5.) * .1
        with TemporaryDirectory() as directory, chdir(directory):
            self.assertFalse(runner._update_q_rotation(1, MASSES))
        assert_array_equal(runner._cntrl_vec, direction)
        assert_array_equal(runner._q_rotation.applied, np.eye(3))

    def test_tracking_rank_failure_leaves_active_direction_and_reference_intact(self):
        coords = np.vstack((COORDS, np.zeros((2, 3))))
        runner = self.configured_runner(0., 0., coords, threshold=5.)
        q_initial = np.vstack((MODES[0], np.zeros((2, 3))))
        valid = coords @ rigid_rotation([0., 0., 1.], 9.) * .1
        invalid = coords.copy()
        invalid[:, 1:] = 0.
        engine = Mock()
        box = np.eye(3) * 5.
        zeros = np.zeros_like(coords)
        engine.run_cycle.side_effect = [(valid, zeros, box), (invalid * .1, zeros, box)]
        with TemporaryDirectory() as directory, chdir(directory), patch(
            "pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine,
        ), patch(
            "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=q_initial,
        ), patch("pyadmd.simulation.runner.shutil.copy"), patch("builtins.print"):
            runner.cwd = directory
            with self.assertRaisesRegex(IndeterminateAlignmentError, "weighted geometry rank"):
                runner.run_simulation(1, 0, 2)
            with open("q_rotation.csv", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([row["event"] for row in rows], ["reoriented", "indeterminate"])
        self.assertIn("weighted geometry rank", rows[-1]["diagnostic"])
        self.assertEqual(engine.set_velocities.call_count, 1)
        assert_allclose(runner._cntrl_vec, q_initial @ runner._q_rotation.applied)
        assert_allclose(runner._align_ref_pos_nm, coords * .1)
        assert_allclose(runner._enm_basis_ref_pos_nm, coords * .1)

    def test_disabled_tracking_performs_no_fit_and_keeps_existing_results(self):
        coords = np.vstack((COORDS, np.zeros((2, 3))))
        q_initial = np.vstack((MODES[0], np.zeros((2, 3))))
        frame = coords @ rigid_rotation([0., 0., 1.], 30.) * .1
        zeros = np.zeros_like(coords)
        box = np.eye(3) * 5.

        def run(directory):
            runner = self.configured_runner(0., 0., coords)
            runner.args.no_q_rotation_tracking = True
            runner.cwd = directory
            runner._q_rotation_anchor_indices = Mock(side_effect=AssertionError("tracking is off"))
            runner._update_q_rotation = Mock(side_effect=AssertionError("tracking is off"))
            engine = Mock()
            engine.run_cycle.return_value = frame, zeros, box
            with chdir(directory), patch(
                "pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine,
            ), patch(
                "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=q_initial,
            ), patch("pyadmd.simulation.runner.shutil.copy"), patch("builtins.print"):
                state = runner.run_simulation(1, 0, 3)
                logs = {item.name: item.read_bytes() for item in Path(".").iterdir() if item.is_file()}
            assert_array_equal(runner._cntrl_vec, q_initial)
            assert_allclose(runner._exc_vel_akma,
                            np.sqrt(2 * ENERGY) * q_initial / np.sqrt(runner.sys_mass[:, None]))
            self.assertNotIn("q_rotation.csv", logs)
            self.assertNotIn("_state_q_rotation.npz", logs)
            self.assertEqual(engine.set_velocities.call_count, 3)
            return state, logs

        with TemporaryDirectory() as directory:
            run(directory)

    def test_harmonization_covaries_under_common_rigid_rotation(self):
        global_rotation = rigid_rotation([1., -3., 2.], 57.)
        local_rotation = rigid_rotation([2., 1., -1.], 21.)
        current = COORDS @ local_rotation + [1., 2., 3.]
        new_modes = MODES @ local_rotation
        q_corr = (MODES[0] + .4 * MODES[1] + .2 * MODES[2]) @ local_rotation
        q_corr /= np.linalg.norm(q_corr)

        for alpha, beta in ((0., 0.), (.5, .1)):
            with self.subTest(alpha=alpha, beta=beta):
                results = []
                for rot in (np.eye(3), global_rotation):
                    offset = np.array([4., 3., -2.])
                    args = (MODES[:1] @ rot, new_modes @ rot, q_corr @ rot,
                            COORDS @ rot + offset, current @ rot + offset, MASSES, alpha)
                    active = harmonize_and_transport(*args)
                    q_alpha = active.q_new @ active.rotation.T
                    basis = active.harmonized_modes.reshape(1, -1)
                    q_reference = (args[2] @ active.rotation).reshape(-1)
                    projected = (basis.T @ (basis @ q_reference)).reshape(COORDS.shape)
                    projected_md = projected @ active.rotation.T
                    if beta:
                        result = harmonize_with_diversity(
                            *args, beta, MODES @ rot, STIFFNESS, beta_count=1,
                        )
                        results.append((projected_md, q_alpha, result.transport.q_new, result))
                    else:
                        results.append((projected_md, q_alpha, q_alpha, None))

                (proj_base, alpha_base, q_base, base), (proj_rot, alpha_rot, q_rot, rotated) = results
                assert_allclose(proj_rot, proj_base @ global_rotation, atol=1e-12)
                self.assertAlmostEqual(np.linalg.norm(proj_rot), np.linalg.norm(proj_base))
                assert_allclose(alpha_rot, alpha_base @ global_rotation, atol=1e-12)
                assert_allclose(q_rot, q_base @ global_rotation, atol=1e-12)
                if beta:
                    assert_allclose(rotated.scores, base.scores, atol=1e-12)
                    assert_allclose(rotated.overlap_active, base.overlap_active, atol=1e-12)
                    assert_array_equal(rotated.excluded, base.excluded)
                    assert_array_equal(rotated.selected, base.selected)
                else:
                    assert_allclose(q_base, q_corr, atol=1e-12)

    def test_beta_covariance_for_an_exactly_transverse_candidate(self):
        # An unconstrained reference QR flips the transverse candidate here.
        rotation = np.diag([-1., -1., 1.])
        results = []
        for r in (np.eye(3), rotation):
            modes = MODES @ r
            coords = COORDS @ r
            results.append(harmonize_with_diversity(
                modes[:1], modes, modes[0], coords, coords, MASSES,
                .5, .1, modes, STIFFNESS, beta_count=1,
            ))
        base, rotated = results
        assert_allclose(rotated.scores, base.scores, atol=1e-12)
        assert_array_equal(rotated.excluded, base.excluded)
        assert_array_equal(rotated.selected, base.selected)
        assert_allclose(rotated.transport.q_new, base.transport.q_new @ rotation, atol=1e-12)

    def test_reference_qr_sign_convention_preserves_labeled_axes(self):
        rotation = np.diag([-1., -1., 1.])
        base, _ = _basis(MODES)
        ambient_rotated = (base.T.reshape(MODES.shape) @ rotation).reshape(3, -1).T
        rotated_raw, _ = _basis(MODES @ rotation)
        self.assertAlmostEqual(float(ambient_rotated[:, 1] @ rotated_raw[:, 1]), -1.)

        # Include a non-orthonormal basis to verify the QR factorization itself.
        modes = MODES.copy()
        modes[1] += .4 * modes[0]
        for frame in (np.eye(3), rotation, rigid_rotation([1., 2., -3.], 57.)):
            vectors = modes @ frame
            basis, triangular = _basis(vectors, positive_diagonal=True)
            assert_allclose(basis @ triangular, vectors.reshape(3, -1).T, atol=1e-12)
            assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
            assert_allclose(basis.T.reshape(MODES.shape), MODES @ frame, atol=1e-12)
            self.assertTrue(np.all(np.diag(triangular) > 0.))

    def test_oriented_reference_qr_preserves_beta_at_and_near_transversality(self):
        local = rigid_rotation([2., 1., -1.], 21.)
        rotations = [np.eye(3), np.diag([-1., -1., 1.]),
                     rigid_rotation([1., -3., 2.], 57.)]
        for epsilon in (0., -1e-12, 1e-12, -8e-12, 8e-12):
            with self.subTest(component_before_alpha=epsilon):
                q_corr = (MODES[0] + epsilon * MODES[1]) @ local
                q_corr /= np.linalg.norm(q_corr)
                for frame in rotations:
                    old_modes = MODES @ frame
                    new_modes = MODES @ local @ frame
                    old, new = COORDS @ frame, COORDS @ local @ frame + [1., 2., 3.]
                    args = (old_modes[:1], new_modes, q_corr @ frame, old, new,
                            MASSES, .5, .1, old_modes, STIFFNESS)
                    result = harmonize_with_diversity(*args, beta_count=1)
                    # Near p=1 the unchanged sqrt(1-p**2) amplifies round-off.
                    assert_allclose(result.scores, [0., 1. / np.sqrt(2.), 1. / np.sqrt(3.)],
                                    atol=4e-8)
                    assert_allclose(result.stiffness, np.diag(STIFFNESS), atol=1e-12)
                    assert_array_equal(result.excluded, [0])
                    assert_array_equal(result.selected, [1])
                    projection = result.projections[1]
                    if abs(epsilon) <= 1e-12:
                        self.assertLess(abs(projection), 1e-12)
                        self.assertEqual(result.coefficients[0], 1.)
                    else:
                        self.assertGreater(abs(projection), 1e-12)
                        self.assertEqual(result.coefficients[0], np.sign(epsilon))
                    if np.array_equal(frame, np.eye(3)):
                        reference_q = result.transport.q_new
                        reference_reservoir = result.reservoir_modes
                    else:
                        assert_allclose(result.transport.q_new, reference_q @ frame, atol=1e-12)
                        assert_allclose(result.reservoir_modes, reference_reservoir @ frame, atol=1e-12)

    def test_beta_rejects_rank_deficient_reference_and_tracks_nearly_dependent_basis(self):
        deficient = MODES.copy()
        deficient[1] = deficient[0]
        with self.assertRaisesRegex(ValueError, "basis must have full column rank"):
            harmonize_with_diversity(
                MODES[:1], MODES, MODES[0], COORDS, COORDS, MASSES,
                .5, .1, deficient, STIFFNESS, beta_count=1,
            )
        with self.assertRaisesRegex(ValueError, "basis must have full column rank"):
            harmonize_with_diversity(
                MODES[:1], deficient, MODES[0], COORDS, COORDS, MASSES,
                .5, .1, MODES, STIFFNESS, beta_count=1,
            )

        nearly_dependent = MODES.copy()
        nearly_dependent[1] = MODES[0] + 1e-8 * MODES[1]
        base = harmonize_with_diversity(
            MODES[:1], MODES, MODES[0], COORDS, COORDS, MASSES,
            .5, .1, nearly_dependent, STIFFNESS, beta_count=1,
        )
        for rot in (np.diag([-1., -1., 1.]), rigid_rotation([1., 2., -3.], 57.)):
            with self.subTest(rotation=rot.tolist()):
                modes = MODES @ rot
                coords = COORDS @ rot
                rotated = harmonize_with_diversity(
                    modes[:1], modes, modes[0], coords, coords, MASSES,
                    .5, .1, nearly_dependent @ rot, STIFFNESS, beta_count=1,
                )
                assert_array_equal(rotated.selected, base.selected)
                assert_allclose(rotated.scores, base.scores, atol=4e-8)
                assert_allclose(rotated.transport.q_new, base.transport.q_new @ rot, atol=1e-8)

    def test_beta_validates_overlap_independently_of_basis_ranks(self):
        new_axes = np.eye(12)[[3, 4, 5]].reshape(3, 4, 3)
        labels = [11, 13, 15]
        for epsilon in (0., 1e-10):
            mixed = new_axes.copy()
            mixed[:2] = MODES[:2]
            mixed[2] = np.sqrt(1. - epsilon**2) * new_axes[2] + epsilon * MODES[2]
            for rot in (np.eye(3), rigid_rotation([1., 2., 3.], 55.)):
                with self.subTest(epsilon=epsilon, rotation=rot.tolist()):
                    with self.assertRaisesRegex(
                        IndeterminateReservoirError,
                        r"rank 2/3.*singular values=.*tolerance=.*physical search modes=\[11, 13, 15\].*directions=\[15\]",
                    ):
                        harmonize_with_diversity(
                            MODES[:1] @ rot, mixed @ rot, MODES[0] @ rot, COORDS @ rot,
                            COORDS @ rot, MASSES, .5, .1, MODES @ rot, STIFFNESS,
                            beta_count=1, mode_labels=labels,
                        )
        # A configured floor allows this full-rank but weak overlap explicitly.
        result = harmonize_with_diversity(
            MODES[:1], mixed, MODES[0], COORDS, COORDS, MASSES, .5, .1, MODES,
            STIFFNESS, beta_count=1, mode_labels=labels, overlap_rtol=1e-12,
        )
        self.assertGreater(result.reservoir_singular_values[-1], 1e-12)
        with self.assertRaisesRegex(IndeterminateReservoirError, "rank 0/3"):
            harmonize_with_diversity(
                MODES[:1], new_axes, MODES[0], COORDS, COORDS, MASSES,
                .5, .1, MODES, STIFFNESS, beta_count=1,
            )

    def test_aligned_gate_and_mean_ignore_pure_rigid_displacements(self):
        q = MODES[0]
        # The two geometries may have unrelated rigid poses.
        orientations = ((np.eye(3), np.eye(3)),
                        (rigid_rotation([2., 1., -1.], 73.),
                         rigid_rotation([1., 3., 2.], 123.)))
        for r_previous, r_current in orientations:
            previous = COORDS @ r_previous + [-3., 7., 5.]
            current = (COORDS + [4., -2., 3.]) @ r_current
            gate, angular = aligned_displacements(current, previous, COORDS, COORDS)
            self.assertGreater(projected_rms((current - COORDS) * np.sqrt(MASSES[:, None]),
                                             q @ r_current), .5)
            self.assertLess(projected_rms(gate, q @ r_current), 1e-12)
            self.assertLess(np.linalg.norm(angular), 1e-10)

    def test_runner_rigid_motion_transports_q_without_triggering_correction_or_enm(self):
        rigid = rigid_rotation([0., 0., 1.], 90.)
        current = COORDS @ rigid
        weights = np.sqrt(MASSES[:, None])
        raw = (current - COORDS) * weights
        average, r_avg = _kabsch_align((current + COORDS) * .5, COORDS, MASSES)
        residual = ((average - COORDS) * weights) @ r_avg.T
        q_rot = raw / np.linalg.norm(raw) - residual / np.linalg.norm(residual)
        q_rot /= np.linalg.norm(q_rot)

        cases = (("translation", COORDS + [4., 0., 0.], MODES[0]),
                 ("rotation", current, q_rot))
        full_coords = np.vstack((COORDS, np.zeros((2, 3))))
        box = np.eye(3) * 5.
        for (label, frame, direction), (alpha, beta) in product(cases, ((0., 0.), (.5, .1))):
            with self.subTest(motion=label, alpha=alpha, beta=beta), TemporaryDirectory() as directory, chdir(directory):
                self.assertGreater(projected_rms((frame - COORDS) * weights, direction), .5)
                runner = self.configured_runner(alpha, beta, full_coords)
                runner.cwd = directory
                runner._recompute_enm_modes = Mock()
                q = np.vstack((direction, np.zeros((2, 3))))
                full_frame = np.vstack((frame, full_coords[4:])) * .1
                engine = Mock()
                engine.run_cycle.return_value = full_frame, np.zeros_like(full_frame), box
                with patch("pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine), patch(
                    "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=q,
                ), patch("pyadmd.simulation.runner.shutil.copy"), patch("builtins.print"), patch.object(
                    runner, "_correct_excitation_direction", wraps=runner._correct_excitation_direction,
                ) as angular_test:
                    state = runner.run_simulation(1, 0, 1)
                angular_test.assert_not_called()
                runner._recompute_enm_modes.assert_not_called()
                self.assertEqual(state, {"cnt": 1, "qrms_correc": .5})
                expected = q @ rigid if label == "rotation" else q
                assert_allclose(runner._cntrl_vec, expected, atol=1e-12)
                assert_allclose(runner._align_ref_pos_nm, full_coords * .1)
                assert_allclose(runner._enm_basis_ref_pos_nm, full_coords * .1)

    def test_alignment_rejects_collinear_quasi_collinear_and_zero_weight_geometry(self):
        rotation = rigid_rotation([1., 2., 3.], 90.)
        line = np.column_stack((np.arange(4.), np.zeros((4, 2))))
        near_line = line.copy()
        near_line[1, 1] = 1e-10
        for reference, weights in ((COORDS[:1], MASSES[:1]), (COORDS[:2], MASSES[:2]),
                                   (line, MASSES), (near_line, MASSES),
                                   (COORDS, np.array([1., 1., 0., 0.]))):
            mobile = reference @ rotation + [4., -2., 3.]
            with self.subTest(reference=reference.tolist(), weights=weights.tolist()), patch(
                "pyadmd.geometry.mda_rotation_matrix",
            ) as quaternion:
                for solver in (_kabsch_align, kabsch_rotation):
                    with self.assertRaisesRegex(IndeterminateAlignmentError, "weighted geometry rank"):
                        solver(mobile, reference, weights)
                quaternion.assert_not_called()

    def test_alignment_rejects_singular_covariance_between_valid_planes(self):
        a = np.array([-1., -1., 1., 1.])
        b = np.array([-1., 1., -1., 1.])
        c = a * b
        mobile = np.column_stack((a, b, np.zeros(4)))
        reference = np.column_stack((a, c, np.zeros(4)))
        for solver in (_kabsch_align, kabsch_rotation):
            with self.subTest(solver=solver.__name__), self.assertRaisesRegex(
                IndeterminateAlignmentError, "weighted covariance rank 1 < 2",
            ):
                solver(mobile, reference, np.ones(4))

    def test_planar_geometry_rotates_correctly_with_quaternion_and_svd_fallback(self):
        rotation = rigid_rotation([1., 2., 3.], 68.)
        reference = COORDS[:3]
        mobile = reference @ rotation + [2., -7., 4.]
        weights = MASSES[:3]
        aligned, qcp = _kabsch_align(mobile, reference, weights)
        assert_allclose(aligned, reference, atol=1e-12)
        assert_allclose(qcp, rotation.T, atol=1e-12)
        with patch(
            "pyadmd.geometry.mda_rotation_matrix", return_value=(np.full((3, 3), np.nan), np.nan),
        ):
            aligned, svd = _kabsch_align(mobile, reference, weights)
        assert_allclose(aligned, reference, atol=1e-12)
        assert_allclose(svd, rotation.T, atol=1e-12)

    def test_indeterminate_angular_fit_leaves_references_and_direction_unwritten(self):
        coords = np.vstack((COORDS, np.zeros((2, 3)))) * .1
        for alpha, beta in ((0., 0.), (.5, .1)):
            with self.subTest(alpha=alpha, beta=beta):
                runner = self.configured_runner(alpha, beta, coords * 10.)
                runner._align_ref_pos_nm = coords.copy()
                runner._correc_ref_pos_nm = coords.copy()
                runner._avg_pos_nm = None
                runner._curr_pos_nm = coords.copy()
                runner._prev_pos_nm = coords.copy()
                runner._prev_pos_nm[:4, 1:] = 0.
                runner._cntrl_vec = np.vstack((MODES[0], np.zeros((2, 3))))
                q = runner._cntrl_vec.copy()
                with self.assertRaisesRegex(IndeterminateAlignmentError, "weighted geometry rank"):
                    runner._correct_excitation_direction(1, 2, q, 1, np.arange(4), MASSES)
                assert_array_equal(runner._align_ref_pos_nm, coords)
                assert_array_equal(runner._correc_ref_pos_nm, coords)
                assert_array_equal(runner._cntrl_vec, q)
                self.assertIsNone(runner._avg_pos_nm)
                runner.mode_exciter._write_vector.assert_not_called()

    def test_adaptive_restart_uses_checkpoint_pose_for_next_average(self):
        full_coords = np.vstack((COORDS, np.zeros((2, 3))))
        checkpoint_positions = full_coords * .2 + .3
        for alpha, beta in ((0., 0.), (.5, .1)):
            with self.subTest(alpha=alpha, beta=beta), TemporaryDirectory() as directory, chdir(directory):
                runner = self.configured_runner(alpha, beta, full_coords)
                runner.cwd = directory
                runner._load_correction_state = Mock(return_value=(1, 1, .5))
                runner._cntrl_vec = np.zeros_like(full_coords)
                runner._exc_vel_akma = np.zeros_like(full_coords)
                runner._align_ref_pos_nm = full_coords * .1
                replica = Path("rep1")
                replica.mkdir()
                (replica / "checkpoint.chk").touch()
                engine = Mock()
                engine.simulation.currentStep = runner.args.n_steps
                state = engine.simulation.context.getState.return_value
                state.getTime.return_value = .1 * unit.picosecond
                state.getPositions.return_value = unit.Quantity(checkpoint_positions, unit.nanometer)
                with patch("pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine), patch("builtins.print"):
                    runner.run_simulation(1, 1, 1)
                engine.run_cycle.assert_not_called()
                assert_allclose(runner._prev_pos_nm, checkpoint_positions)
                assert_allclose(runner._curr_pos_nm, checkpoint_positions)
                assert_allclose(runner._align_ref_pos_nm, full_coords * .1)

    def test_aligned_gate_retains_response_to_an_internal_deformation(self):
        current = COORDS * [2.5, .9, 1.1]
        previous = COORDS * [1.5, .95, 1.05]
        gate, angular = aligned_displacements(current, previous, COORDS, COORDS)
        q = -angular / np.linalg.norm(angular)
        self.assertGreater(projected_rms(gate, q), .5)
        self.assertAlmostEqual(float(np.sum(q * angular / np.linalg.norm(angular))), -1.)
        r = rigid_rotation([1., -2., 3.], 80.)
        gate_rot, angular_rot = aligned_displacements(
            current @ r + [7., -2., 3.], previous @ r + [-2., 3., 4.], COORDS, COORDS,
        )
        assert_allclose(gate_rot, gate @ r, atol=1e-12)
        assert_allclose(angular_rot, angular @ r, atol=1e-12)
        self.assertAlmostEqual(projected_rms(gate_rot, q @ r), projected_rms(gate, q))

    def test_event_then_angular_correction_then_enm_transport_in_runner(self):
        small = rigid_rotation([0., 0., 1.], 3.)
        applied = rigid_rotation([0., 0., 1.], 9.)
        coords = np.vstack((COORDS, [[9., 7., 4.], [-5., -6., -7.]]))
        frames = [coords.copy() for _ in range(3)]
        frames[0][:4] = COORDS @ small
        frames[1][:4] = COORDS @ applied
        frames[2][:4] = frames[1][:4]
        frames[2][0] -= [3., 0., 0.]
        for i, frame in enumerate(frames, start=1):
            frame[4:] += [100. * i, -77. * i, 16.]
        q_initial = np.vstack((MODES[0], np.zeros((2, 3))))
        new_modes = MODES @ applied
        box = np.eye(3) * 5.
        zeros = np.zeros_like(coords)
        selected = np.arange(4)
        _, expected_displacement = aligned_displacements(
            frames[2][selected], frames[1][selected], COORDS, COORDS,
        )
        expected_q_corr = expected_displacement / np.linalg.norm(expected_displacement)
        cur_aligned, r_current = _kabsch_align(frames[2][selected], COORDS, MASSES)
        prev_aligned, _ = _kabsch_align(frames[1][selected], COORDS, MASSES)
        mean_ref = .5 * (cur_aligned + prev_aligned)
        current_center = np.average(frames[2][selected], axis=0, weights=MASSES)
        reference_center = np.average(COORDS, axis=0, weights=MASSES)
        mean_current = (mean_ref - reference_center) @ r_current.T + current_center
        expected_angular_reference = frames[2].copy() * .1
        expected_angular_reference[selected] = mean_current * .1

        for alpha, beta in ((0., 0.), (.5, .1)):
            with self.subTest(alpha=alpha, beta=beta):
                runner = self.configured_runner(alpha, beta, coords)
                trace = []
                samples = {}
                engine = Mock()
                engine.run_cycle.side_effect = [(frame * .1, zeros, box) for frame in frames]
                update = runner._update_q_rotation

                def observe(loop, masses):
                    updated = update(loop, masses)
                    if updated:
                        trace.append(("rotation", loop))
                    if loop <= 2:
                        expected = q_initial if loop == 1 else q_initial @ applied
                        assert_allclose(runner._cntrl_vec, expected, atol=1e-12)
                    assert_allclose(runner._enm_basis_ref_pos_nm, coords * 0.1)
                    assert_allclose(runner._align_ref_pos_nm, coords * 0.1)
                    return updated

                runner._update_q_rotation = observe
                angular = runner._correct_excitation_direction

                def correct(rep, loop, q, count, selection, masses, *, publish=True):
                    trace.append(("angular", loop))
                    new_count = angular(rep, loop, q, count, selection, masses, publish=publish)
                    self.assertEqual(new_count, count + 1)
                    samples["q_corr"] = runner._cntrl_vec.copy()
                    assert_allclose(samples["q_corr"][selected], expected_q_corr, atol=1e-12)
                    assert_allclose(runner._enm_basis_ref_pos_nm, coords * 0.1)
                    assert_allclose(runner._align_ref_pos_nm, expected_angular_reference, atol=1e-12)
                    assert_allclose(runner._q_rotation.reference_ang,
                                    COORDS - COORDS.mean(axis=0), atol=1e-12)
                    return new_count

                runner._correct_excitation_direction = correct
                runner._read_enm_basis = Mock(return_value=new_modes)
                runner._read_diversity_spectrum = Mock(return_value=(new_modes, STIFFNESS))
                transport = runner._transport_q_through_enm_subspace

                def track_transport(rep, loop, active, search, count, base, selection, masses):
                    trace.append(("enm", loop))
                    transport(rep, loop, active, search, count, base, selection, masses)

                runner._transport_q_through_enm_subspace = track_transport
                with TemporaryDirectory() as directory, chdir(directory), patch(
                    "pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine,
                ), patch(
                    "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=q_initial,
                ), patch("pyadmd.simulation.runner.shutil.copy"), patch("builtins.print"), patch(
                    "pyadmd.simulation.runner.ENMCalculator.compute_enm",
                ), patch("pyadmd.simulation.runner.write_diversity_spectrum"), patch(
                    "pyadmd.simulation.runner.harmonize_and_transport", wraps=harmonize_and_transport,
                ) as alpha_call, patch(
                    "pyadmd.simulation.runner.harmonize_with_diversity", wraps=harmonize_with_diversity,
                ) as beta_call:
                    runner.cwd = directory
                    state = runner.run_simulation(1, 0, 3)
                    with open("q_rotation.csv", newline="") as stream:
                        rows = list(csv.DictReader(stream))
                self.assertEqual([row["event"] for row in rows],
                                 ["below_threshold", "reoriented", "reoriented"])
                assert_allclose([float(row["angle_deg"]) for row in rows[:2]], [3., 9.])
                self.assertGreater(float(rows[2]["rmsd_ang"]), 0.5)
                assert_array_equal(runner._q_rotation_anchor_ix, selected)

                self.assertEqual(state["cnt"], 2)
                self.assertEqual(trace, [
                    ("rotation", 2), ("rotation", 3), ("angular", 3), ("enm", 3),
                ])
                q_corr = samples["q_corr"][selected]
                r_enm = kabsch_rotation(frames[2][selected], COORDS, MASSES)
                self.assertGreater(np.linalg.norm(q_corr @ r_enm - q_corr), 1e-3)
                if beta:
                    beta_call.assert_called_once()
                    args = beta_call.call_args.args
                    assert_allclose(args[2], q_corr)
                    assert_allclose(args[3], COORDS)
                    assert_allclose(args[4], frames[2][selected])
                    expected = harmonize_with_diversity(
                        MODES[:2], new_modes, q_corr, COORDS, frames[2][selected],
                        MASSES, alpha, beta, MODES, STIFFNESS, beta_count=1,
                    ).transport.q_new
                else:
                    alpha_call.assert_called_once()
                    args = alpha_call.call_args.kwargs
                    assert_allclose(args["q_old"], q_corr)
                    assert_allclose(args["old_coords"], COORDS)
                    assert_allclose(args["new_coords"], frames[2][selected])
                    expected = q_corr
                assert_allclose(runner._cntrl_vec[selected], expected, atol=1e-12)
                assert_allclose(runner._enm_basis_ref_pos_nm, frames[2] * 0.1)
                assert_allclose(runner._align_ref_pos_nm, expected_angular_reference, atol=1e-12)
                next_tracker = runner._q_rotation
                expected_anchors = frames[2][selected]
                assert_allclose(next_tracker.reference_ang,
                                expected_anchors - expected_anchors.mean(axis=0))
                assert_allclose(next_tracker.q_reference, runner._cntrl_vec[selected])
                assert_array_equal(next_tracker.applied, np.eye(3))
                self.assertLess(next_tracker.measure(expected_anchors)[1], 1e-12)
                assert_array_equal(runner._cntrl_vec[4:], 0.)
                self.assertEqual(engine.set_velocities.call_count, 3)
                velocity = engine.set_velocities.call_args.args[0] / AKMA_VEL_TO_NM_PS
                assert_allclose(.5 * np.sum(runner.sys_mass[:, None] * velocity**2), ENERGY)

    def test_failed_enm_build_leaves_last_enm_reference_intact(self):
        rotation = rigid_rotation([1., 2., 3.], 31.)
        coords = np.vstack((COORDS, np.zeros((2, 3))))
        q_corr = np.vstack((MODES[0] @ rotation, np.zeros((2, 3))))
        for beta in (0., .1):
            with self.subTest(beta=beta), patch(
                "pyadmd.simulation.runner.ENMCalculator.compute_enm",
                side_effect=ValueError("synthetic ENM failure"),
            ), patch("pyadmd.simulation.runner.write_diversity_spectrum",
                     side_effect=ValueError("synthetic ENM failure")), patch(
                "pyadmd.simulation.runner.os.path.exists", return_value=True,
            ), patch("pyadmd.simulation.runner.shutil.copy") as archive, patch("builtins.print"):
                runner = self.configured_runner(.5, beta, coords)
                runner._initialize_enm_subspace([7, 8], np.arange(4))
                runner._curr_pos_nm = (coords @ rotation + 3.) * .1
                runner._cntrl_vec = q_corr.copy()
                runner._exc_vel_akma = runner._excite_control_vector(q_corr, ENERGY, runner.sys_mass)
                if beta:
                    with self.assertRaisesRegex(RuntimeError, "beta ENM update failed"):
                        runner._recompute_enm_modes_impl(1, 8, [7, 8], 2)
                    archive.assert_not_called()
                else:
                    runner._recompute_enm_modes_impl(1, 8, [7, 8], 2)
                    assert_allclose(runner._cntrl_vec, q_corr)
                    self.assertEqual(archive.call_count, 2)
                assert_allclose(runner._enm_basis_ref_pos_nm, coords * 0.1)
                assert_array_equal(runner._enm_basis_modes, MODES[:2])
                assert_array_equal(runner._enm_reservoir_modes, MODES)

    def test_second_recalculation_with_weak_overlap_keeps_first_update_intact(self):
        base = np.vstack((COORDS, np.zeros((2, 3))))
        selected = np.arange(4)
        runner = self.configured_runner(.5, .1, base)
        runner._initialize_enm_subspace([7, 8], selected)
        runner._align_ref_pos_nm = base * .1
        runner._correc_ref_pos_nm = base * .1
        runner._avg_pos_nm = None
        runner.qrms_correc = .5

        first_rotation = rigid_rotation([1., 3., 2.], 19.)
        second_rotation = rigid_rotation([3., 1., -1.], -28.)
        first_previous = (COORDS * [2.8, .96, 1.1]) @ rigid_rotation([1., 0., 2.], -11.)
        first_current = (COORDS * [4.2, .90, 1.20]) @ first_rotation
        second_previous = (COORDS * [1.6, .98, 1.05]) @ rigid_rotation([1., -1., 2.], -17.)
        second_current = (COORDS * [.50, 1., 1.]) @ second_rotation
        first_modes = MODES @ first_rotation
        second_modes = np.eye(12)[[0, 1, 3]].reshape(3, 4, 3) @ second_rotation
        runner._read_diversity_spectrum = Mock(side_effect=[
            (first_modes, STIFFNESS), (second_modes, STIFFNESS),
        ])

        def full_positions(selected_coords):
            full = base.copy()
            full[selected] = selected_coords
            return full * .1

        _, displacement = aligned_displacements(first_current, first_previous, COORDS, COORDS)
        runner._cntrl_vec = np.vstack((-displacement / np.linalg.norm(displacement), np.zeros((2, 3))))
        runner._exc_vel_akma = runner._excite_control_vector(runner._cntrl_vec, ENERGY, runner.sys_mass)
        fields = (
            "_cntrl_vec", "_exc_vel_akma", "_enm_basis_modes", "_enm_reservoir_modes",
            "_enm_basis_ref_pos_nm", "_correc_ref_pos_nm", "_align_ref_pos_nm", "_avg_pos_nm",
            "qrms_correc",
        )

        with TemporaryDirectory() as directory, chdir(directory), patch(
            "pyadmd.simulation.runner.write_diversity_spectrum",
        ), patch("builtins.print"):
            runner.mode_exciter._write_vector.side_effect = (
                lambda array, name, _coor: Path(name).write_bytes(array.tobytes())
            )
            runner._prev_pos_nm = full_positions(first_previous)
            runner._curr_pos_nm = full_positions(first_current)
            count = runner._correct_and_recompute_harmonized(1, 2, [7, 8], 1, selected, MASSES)
            self.assertEqual(count, 2)
            assert_allclose(runner._enm_basis_ref_pos_nm, runner._curr_pos_nm)
            self.assertTrue(Path("subspace_diversity_2.npz").is_file())
            saved = {field: np.asarray(getattr(runner, field)).copy() for field in fields}
            files = {item.name: item.read_bytes() for item in Path(".").iterdir() if item.is_file()}
            runner.mode_exciter._write_vector.reset_mock()

            runner._prev_pos_nm = full_positions(second_previous)
            runner._curr_pos_nm = full_positions(second_current)
            with self.assertRaisesRegex(RuntimeError, r"rank 2/3.*physical search modes=\[7, 8, 9\]"):
                runner._correct_and_recompute_harmonized(1, 3, [7, 8], count, selected, MASSES)
            runner.mode_exciter._write_vector.assert_not_called()
            for field, value in saved.items():
                assert_array_equal(getattr(runner, field), value, err_msg=field)
            self.assertEqual(
                {item.name: item.read_bytes() for item in Path(".").iterdir() if item.is_file()}, files,
            )

    def test_indeterminate_enm_alignment_rejects_pending_correction(self):
        base = np.vstack((COORDS, np.zeros((2, 3))))
        selected = np.arange(4)
        current = COORDS * [3.5, 1., 1.]
        _, displacement = aligned_displacements(current, COORDS, COORDS, COORDS)
        initial = np.vstack((-displacement / np.linalg.norm(displacement), np.zeros((2, 3))))

        for alpha, beta in ((0., 0.), (.5, .1)):
            with self.subTest(alpha=alpha, beta=beta), patch(
                "pyadmd.simulation.runner.ENMCalculator.compute_enm",
            ), patch("pyadmd.simulation.runner.write_diversity_spectrum"), patch("builtins.print"):
                runner = self.configured_runner(alpha, beta, base)
                runner._initialize_enm_subspace([7, 8], selected)
                runner._enm_basis_ref_pos_nm[:4, 1:] = 0.
                old_enm = runner._enm_basis_ref_pos_nm.copy()
                runner._align_ref_pos_nm = runner._correc_ref_pos_nm = base * .1
                runner._prev_pos_nm = base * .1
                runner._curr_pos_nm = np.vstack((current, base[4:])) * .1
                runner._avg_pos_nm = None
                runner.qrms_correc = .5
                runner._cntrl_vec = initial.copy()
                runner._exc_vel_akma = runner._excite_control_vector(initial, ENERGY, runner.sys_mass)
                old_velocity = runner._exc_vel_akma.copy()
                runner._read_enm_basis = Mock(return_value=MODES)
                runner._read_diversity_spectrum = Mock(return_value=(MODES, STIFFNESS))

                with self.assertRaisesRegex(IndeterminateAlignmentError, "reference weighted geometry rank"):
                    runner._correct_and_recompute_harmonized(1, 2, [7, 8], 1, selected, MASSES)
                runner.mode_exciter._write_vector.assert_not_called()
                assert_array_equal(runner._cntrl_vec, initial)
                assert_array_equal(runner._exc_vel_akma, old_velocity)
                assert_array_equal(runner._enm_basis_ref_pos_nm, old_enm)
                assert_array_equal(runner._align_ref_pos_nm, base * .1)
                assert_array_equal(runner._correc_ref_pos_nm, base * .1)
                self.assertIsNone(runner._avg_pos_nm)
                self.assertEqual(runner.qrms_correc, .5)

    def configured_runner(self, alpha, beta, coords, *, threshold=None):
        runner = SimulationRunner.__new__(SimulationRunner)
        runner.args = SimpleNamespace(
            model="HEAVY", modes="7,8", subspace_search_modes="7,8,9",
            recalc=True, recalc_method="harmonized", subspace_alpha=alpha,
            subspace_beta=beta, subspace_beta_count=1, no_correc=False,
            fixed=False, n_steps=50,
        )
        if threshold is not None:
            runner.args.q_rotation_threshold = threshold
        runner.console = ConsoleConfig()
        runner.n_atoms = len(coords)
        runner.energy = ENERGY
        runner.bottom, runner.top = .75 * ENERGY, 1.25 * ENERGY
        runner.globfreq = runner.cos_alpha = .5
        runner.sys_mass = np.r_[MASSES, 16., 16.]
        runner.sys_coor = SimpleNamespace(atoms=SimpleNamespace(n_atoms=len(coords)))
        runner.mode_exciter = Mock()
        runner.psffile = "unused.psf"
        runner._omm_system = None
        # Four heavy biomolecular atoms, a biomolecular hydrogen, and solvent oxygen.
        topology = app.Topology()
        chain = topology.addChain()
        biomol = topology.addResidue("ALA", chain)
        solvent = topology.addResidue("HOH", chain)
        for i, z in enumerate((6, 7, 8, 6, 1, 8)):
            topology.addAtom(f"A{i}", app.Element.getByAtomicNumber(z),
                             biomol if i < 5 else solvent)
        topology.setUnitCellDimensions([5., 5., 5.] * unit.nanometer)
        runner._psf_omm = SimpleNamespace(topology=topology)
        runner._ref_universe = Mock()
        runner._ref_universe.select_atoms.return_value.ix = np.arange(5)
        runner._platform, runner._temperature, runner._n_threads = "CPU", 300., 1
        runner._nh_frequency = 1.
        runner._init_pos_nm = coords * 0.1
        runner._init_state = SystemState(runner._init_pos_nm, np.zeros_like(coords), np.eye(3) * 5.)
        selection = MagicMock(ix=np.arange(4), masses=MASSES)
        selection.__len__.return_value = 4
        runner._enm_selection_atoms = Mock(return_value=selection)
        runner._validate_enm_selection = Mock()
        runner._save_cycle_state = Mock()
        runner._checkpoint_time_ps = Mock(return_value=0.)
        runner._release_memory = Mock()

        def initialize(_labels, _indices):
            runner._enm_basis_modes = MODES[:2].copy()
            runner._enm_reservoir_modes = MODES.copy()
            runner._enm_basis_ref_pos_nm = runner._init_pos_nm.copy()

        runner._initialize_enm_subspace = initialize
        return runner
