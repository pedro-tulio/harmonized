from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from openmm import app, unit
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_allclose

from pyadmd.console import ConsoleConfig
from pyadmd.constants import AKMA_VEL_TO_NM_PS
from pyadmd.geometry import _kabsch_align
from pyadmd.io.state import SystemState
from pyadmd.modes.diversity import harmonize_with_diversity
from pyadmd.modes.exciter import ModeExciter
from pyadmd.modes.subspace import kabsch_rotation
from pyadmd.simulation.runner import SimulationRunner


def alpha_zero_reference_to_md(q_reference, rotation):
    """Test oracle for an already aligned direction with alpha=beta=0."""
    direction = q_reference / np.linalg.norm(q_reference)
    return direction @ rotation.T


class HarmonizedTests(unittest.TestCase):
    def setUp(self):
        self.coords = np.array([
            [0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.],
        ])
        self.masses = np.array([12., 14., 16., 31.])
        self.indices = np.arange(len(self.coords))
        self.rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        self.modes = np.eye(self.coords.size)[:3].reshape(3, *self.coords.shape)
        self.energy = 2.5

    def runner(self, alpha=1., beta=0.):
        runner = SimulationRunner.__new__(SimulationRunner)
        runner.args = SimpleNamespace(
            recalc=True, recalc_method="harmonized", subspace_alpha=alpha,
            subspace_beta=beta, subspace_beta_count=1,
        )
        runner.n_atoms = len(self.coords)
        runner.energy = self.energy
        runner.sys_coor = SimpleNamespace(atoms=SimpleNamespace(n_atoms=runner.n_atoms))
        runner.console = SimpleNamespace(PGM_NAM="", EXT="", STD="")
        runner.cos_alpha = 0.5
        runner.mode_exciter = Mock()
        runner._enm_basis_modes = self.modes[:2].copy()
        runner._enm_basis_ref_pos_nm = self.coords * 0.1
        runner._enm_reservoir_modes = self.modes.copy()
        return runner

    def transport(self, runner, coords, modes, q, count):
        runner._curr_pos_nm = coords * 0.1
        runner._cntrl_vec = q.copy()
        runner._read_enm_basis = Mock(return_value=modes)
        runner._read_diversity_spectrum = Mock(return_value=(modes, np.diag([1., 2., 3.])))
        with patch("builtins.open", create=True), patch(
            "pyadmd.simulation.runner.shutil.copy"
        ), patch("pyadmd.simulation.runner.np.savez"), patch("builtins.print"):
            runner._transport_q_through_enm_subspace(
                1, count, [7, 8], [7, 8, 9], count, "step",
                self.indices, self.masses,
            )

    def test_alpha_zero_preserves_direction_with_zero_projection(self):
        runner = self.runner(alpha=0.)
        q = self.modes[2] @ self.rotation
        self.transport(
            runner, self.coords @ self.rotation + 5.,
            self.modes @ self.rotation, q, 1,
        )
        assert_allclose(runner._cntrl_vec, q, atol=1e-12)
        assert_allclose(runner._enm_basis_ref_pos_nm, runner._curr_pos_nm)

    def test_alpha_zero_runner_preserves_corrected_direction_in_md_axes(self):
        runner = self.runner(alpha=0., beta=0.)
        q_corr_md = self.modes[0] @ self.rotation
        self.transport(
            runner, self.coords @ self.rotation + 5.,
            self.modes @ self.rotation, q_corr_md, 2,
        )
        assert_allclose(runner._cntrl_vec, q_corr_md, atol=1e-12)

    def test_alpha_zero_reference_direction_only_needs_inverse_rotation(self):
        q_reference = self.modes[0].copy()
        current_coords = self.coords @ self.rotation + 5.
        rotation = kabsch_rotation(current_coords, self.coords, self.masses)
        q_md = alpha_zero_reference_to_md(q_reference, rotation)

        # A 90-degree rotation sends this atom's +x component to +y.
        expected_md = self.modes[1]
        assert_allclose(q_md, expected_md, atol=1e-12)
        assert_allclose(q_md, q_reference @ rotation.T, atol=1e-12)
        assert_allclose(q_reference, self.modes[0], atol=1e-12)

    def test_angular_correction_is_equivariant_for_both_beta_paths(self):
        deformed = self.coords * np.array([1.2, 0.9, 1.1])
        aligned, alignment = _kabsch_align(deformed, self.coords, self.masses)
        displacement = (aligned - self.coords) * np.sqrt(self.masses[:, None])
        displacement = displacement @ alignment.T
        direction = displacement / np.linalg.norm(displacement)

        for beta in (0., 0.25):
            for rotation in (np.eye(3), self.rotation):
                with self.subTest(beta=beta, rotation=rotation.tolist()):
                    runner = self.runner(beta=beta)
                    runner._align_ref_pos_nm = self.coords * 0.1
                    runner._curr_pos_nm = (deformed @ rotation + 5.) * 0.1
                    runner._prev_pos_nm = runner._curr_pos_nm.copy()
                    with patch("builtins.print"):
                        count = runner._correct_excitation_direction(
                            1, 1, -direction @ rotation, 1, self.indices, self.masses,
                        )
                    self.assertEqual(count, 2)
                    assert_allclose(runner._cntrl_vec, direction @ rotation, atol=1e-11)

    def test_rigid_motion_alone_does_not_trigger_angular_correction(self):
        runner = self.runner()
        runner._align_ref_pos_nm = self.coords * 0.1
        runner._curr_pos_nm = (self.coords @ self.rotation + 5.) * 0.1
        runner._prev_pos_nm = runner._curr_pos_nm.copy()
        count = runner._correct_excitation_direction(
            1, 1, self.modes[0] @ self.rotation, 1, self.indices, self.masses,
        )
        self.assertEqual(count, 1)
        runner.mode_exciter._write_vector.assert_not_called()

    def test_active_direction_stays_fixed_in_lab_axes_between_corrections(self):
        runner = self.runner(alpha=0., beta=0.)
        runner.console = ConsoleConfig()
        runner.args.no_correc = runner.args.fixed = False
        runner.args.modes = "7,8"
        runner.args.model = "HEAVY"
        runner.args.no_q_rotation_tracking = True
        runner.args.n_steps = 50
        runner.globfreq = 0.5
        runner.bottom, runner.top = 0.75 * self.energy, 1.25 * self.energy
        runner.sys_mass = self.masses
        runner.psffile = "unused.psf"
        runner._omm_system = None
        topology = app.Topology()
        residue = topology.addResidue("ALA", topology.addChain())
        for index in range(len(self.coords)):
            topology.addAtom(f"C{index}", app.element.carbon, residue)
        runner._psf_omm = SimpleNamespace(topology=topology)
        runner._temperature, runner._platform, runner._n_threads = 300., "CPU", 1
        runner._nh_frequency = 1.
        runner._init_pos_nm = self.coords * 0.1
        box = np.eye(3) * 5.
        zero_velocity = np.zeros_like(self.coords)
        runner._init_state = SystemState(runner._init_pos_nm, zero_velocity, box)
        runner._enm_selection_atoms = Mock(
            return_value=SimpleNamespace(ix=self.indices, masses=self.masses),
        )
        runner._validate_enm_selection = Mock()
        runner._initialize_enm_subspace = Mock()
        runner._recompute_enm_modes = Mock()
        runner._release_memory = Mock()

        q_initial = np.zeros_like(self.coords)
        q_initial[1, 0] = 1.
        target_akma = np.sqrt(2. * self.energy) * q_initial / np.sqrt(self.masses[:, None])
        rotations = []
        for angle in np.deg2rad([30., 60., 90.]):
            c, s = np.cos(angle), np.sin(angle)
            rotations.append(np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]))
        frames = [runner._init_pos_nm @ rotation for rotation in rotations]

        # Zero observed velocities isolate the direction of each reinjection.
        engine = Mock()
        engine.simulation.context.getState.return_value.getTime.return_value = .3 * unit.picosecond

        def cycle(_steps, *, rep, loop):
            assert_allclose(runner._cntrl_vec, q_initial, atol=1e-12)
            assert_allclose(runner._exc_vel_akma, target_akma, atol=1e-12)
            return frames[loop - 1], zero_velocity, box

        engine.run_cycle.side_effect = cycle
        with TemporaryDirectory() as directory, chdir(directory), patch(
            "pyadmd.simulation.runner.OpenMMSimulationEngine", return_value=engine,
        ), patch(
            "pyadmd.simulation.runner.NAMDInputReader.read_nm_vector", return_value=q_initial,
        ), patch("pyadmd.simulation.runner.shutil.copy"), patch("builtins.print"), patch.object(
            runner, "_correct_excitation_direction", wraps=runner._correct_excitation_direction,
        ) as angular_test:
            runner.cwd = directory
            state = runner.run_simulation(1, 0, len(frames))
            projected = np.loadtxt(Path("coor-proj.out"))

        self.assertEqual(state["cnt"], 1)
        self.assertEqual(engine.run_cycle.call_count, len(frames))
        angular_test.assert_not_called()
        runner._recompute_enm_modes.assert_not_called()
        assert_allclose(runner._cntrl_vec, q_initial, atol=1e-12)
        assert_allclose(runner._exc_vel_akma, target_akma, atol=1e-12)
        self.assertEqual(engine.set_velocities.call_count, len(frames))
        for call in engine.set_velocities.call_args_list:
            assert_allclose(call.args[0], target_akma * AKMA_VEL_TO_NM_PS, atol=1e-12)
        self.assertAlmostEqual(float(np.sum(runner._cntrl_vec * (q_initial @ rotations[-1]))), 0.)
        assert_allclose(projected, np.sqrt(self.masses[1]) * (np.cos(np.deg2rad([30, 60, 90])) - 1.),
                        atol=5e-6)

    def test_aligning_before_averaging_prevents_spurious_angular_correction(self):
        runner = self.runner(alpha=0., beta=0.)
        runner._align_ref_pos_nm = self.coords * 0.1
        runner._prev_pos_nm = runner._align_ref_pos_nm.copy()
        current = self.coords @ self.rotation
        runner._curr_pos_nm = current * 0.1

        aligned, _ = _kabsch_align(current, self.coords, self.masses)
        assert_allclose(aligned, self.coords, atol=1e-12)

        average = (self.coords + current) / 2.
        aligned_avg, rotation = _kabsch_align(average, self.coords, self.masses)
        weights = np.sqrt(self.masses[:, None])
        residual = ((aligned_avg - self.coords) * weights) @ rotation.T
        q_corr = residual / np.linalg.norm(residual)

        # This unit direction crosses the projected-displacement gate while
        # pointing away from the non-rigid residual of the raw average.
        raw = (current - self.coords) * weights
        q_active = raw / np.linalg.norm(raw) - q_corr
        q_active /= np.linalg.norm(q_active)
        self.assertGreater(np.abs(np.sum(raw * q_active)) / np.sqrt(self.masses.sum()), 0.5)
        self.assertLess(np.sum(q_corr * q_active), runner.cos_alpha)

        with patch("builtins.print"):
            count = runner._correct_excitation_direction(
                1, 1, q_active, 1, self.indices, self.masses,
            )
        self.assertEqual(count, 1)
        runner.mode_exciter._write_vector.assert_not_called()
        assert_allclose(runner._align_ref_pos_nm, current * 0.1, atol=1e-12)

    def test_two_recalculations_track_direction_and_subspace(self):
        runner = self.runner()
        q = (self.modes[0] + self.modes[1]) / np.sqrt(2.)
        reference_basis = self.modes[:2].reshape(2, -1)
        expected_projector = reference_basis.T @ reference_basis

        for count, rotation in enumerate((self.rotation, self.rotation.T), start=1):
            modes = self.modes[[1, 2, 0]] * np.array([-1., 1., -1.])[:, None, None]
            coords = self.coords @ rotation + count
            self.transport(runner, coords, modes @ rotation, q @ rotation, count)
            assert_allclose(runner._cntrl_vec, q @ rotation, atol=1e-12)
            tracked = (runner._enm_basis_modes @ rotation.T).reshape(2, -1)
            assert_allclose(tracked.T @ tracked, expected_projector, atol=1e-12)
            assert_allclose(runner._enm_basis_ref_pos_nm, coords * 0.1)

    def test_second_recalculation_aligns_to_first_enm_for_both_beta_paths(self):
        first_rotation = self.rotation
        relative_rotation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        second_rotation = first_rotation @ relative_rotation
        first_coords = self.coords @ first_rotation + [4., 1., 2.]
        second_coords = first_coords @ relative_rotation + [-2., 3., 1.]

        for beta, module in ((0., "subspace"), (.25, "diversity")):
            with self.subTest(beta=beta), patch(
                f"pyadmd.modes.{module}.kabsch_rotation", wraps=kabsch_rotation,
            ) as align:
                runner = self.runner(beta=beta)
                runner._init_pos_nm = self.coords * 0.1
                self.transport(runner, first_coords, self.modes @ first_rotation,
                               self.modes[0] @ first_rotation, 2)
                assert_allclose(runner._enm_basis_ref_pos_nm, first_coords * 0.1)

                self.transport(runner, second_coords, self.modes @ second_rotation,
                               self.modes[0] @ second_rotation, 3)

                self.assertEqual(align.call_count, 2)
                first_mobile, first_reference, _ = align.call_args_list[0].args
                second_mobile, second_reference, _ = align.call_args_list[1].args
                assert_allclose(first_mobile, first_coords, atol=1e-12)
                assert_allclose(first_reference, self.coords, atol=1e-12)
                assert_allclose(second_mobile, second_coords, atol=1e-12)
                assert_allclose(second_reference, first_coords, atol=1e-12)
                assert_allclose(kabsch_rotation(second_mobile, second_reference, self.masses),
                                relative_rotation.T, atol=1e-12)
                assert_allclose(runner._enm_basis_ref_pos_nm, second_coords * 0.1)

    def test_beta_prefers_a_softer_candidate_and_adds_the_whole_vector(self):
        beta = 0.25
        q = self.modes[0] + 0.6 * self.modes[2]
        q /= np.linalg.norm(q)
        result = harmonize_with_diversity(
            self.modes[:1], self.modes @ self.rotation, q @ self.rotation,
            self.coords, self.coords @ self.rotation + 5., self.masses,
            0., beta, self.modes, np.diag([1., 4., 2.]), beta_count=1,
        )
        self.assertGreater(result.transverse[1], result.transverse[2])
        self.assertGreater(result.scores[2], result.scores[1])
        self.assertEqual(result.selected.tolist(), [2])
        expected = q + beta * self.modes[2]
        expected /= np.linalg.norm(expected)
        assert_allclose(result.transport.q_new, expected @ self.rotation, atol=1e-12)

    def test_mass_weighted_velocity_has_same_direction_and_energy_for_both_paths(self):
        q = np.ones_like(self.coords)
        unit_q = q / np.linalg.norm(q)
        uniform = np.full(len(self.coords), 12.)
        legacy = ModeExciter(self.runner().console).excite(q, self.energy, uniform)

        for masses in (uniform, self.masses):
            for beta in (0., 0.25):
                with self.subTest(masses=masses.tolist(), beta=beta):
                    v = self.runner(beta=beta)._excite_control_vector(q, self.energy, masses)
                    weighted_v = np.sqrt(masses[:, None]) * v
                    assert_allclose(weighted_v, np.sqrt(2. * self.energy) * unit_q)
                    self.assertAlmostEqual(0.5 * np.sum(masses[:, None] * v ** 2), self.energy)
                    self.assertAlmostEqual(0.5 * np.sum(weighted_v * unit_q) ** 2, self.energy)
                    if masses is uniform:
                        assert_allclose(v, legacy)


if __name__ == "__main__":
    unittest.main()
