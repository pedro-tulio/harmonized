"""Algebraic and file round-trip checks for HEAVY atom mappings."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import MDAnalysis as mda
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pyadmd.console import ConsoleConfig
from pyadmd.enm.spectrum import MODE_NUMBERING
from pyadmd.modes.exciter import ModeExciter
from pyadmd.simulation.runner import SimulationRunner


class HeavyAtomMappingTests(unittest.TestCase):
    def setUp(self):
        self.n_atoms = 11
        self.enm_indices = np.array([1, 2, 4, 5, 7, 8, 10])
        self.heavy_indices = np.array([1, 4, 5, 8, 10])
        self.heavy_rows = np.searchsorted(self.enm_indices, self.heavy_indices)
        self.outside = np.setdiff1d(np.arange(self.n_atoms), self.heavy_indices)
        self.masses = np.array([12., 14., 16., 12., 16.])
        self.console = ConsoleConfig()
        self.exciter = ModeExciter(self.console)
        self.universe = mda.Universe.empty(self.n_atoms, trajectory=True)

    def read_vector(self, path):
        universe = mda.Universe.empty(self.n_atoms)
        return universe.load_new(str(path), format="NAMDBIN").atoms.positions.copy()

    def test_full_system_vector_round_trip_preserves_atom_rows(self):
        direction = np.zeros((self.n_atoms, 3))
        direction[self.heavy_indices] = np.arange(1., 16.).reshape(5, 3)
        with TemporaryDirectory() as folder:
            path = Path(folder, "direction.vec")
            self.exciter._write_vector(direction, str(path), self.universe)
            assert_array_equal(self.read_vector(path), direction)

    def test_initial_combination_embeds_rows_by_full_system_index(self):
        # Native ENM combinations include zero rows for biomolecular hydrogens.
        local = np.zeros((len(self.enm_indices), 3))
        local[self.heavy_rows] = np.arange(1., 16.).reshape(5, 3)
        layouts = {
            "biomolecule first": np.arange(len(local)),
            "water first": np.arange(3, 3 + len(local)),
            "noncontiguous biomolecule": self.enm_indices,
            "explicit nonmonotonic order": self.enm_indices[::-1],
        }
        for layout, indices in layouts.items():
            with self.subTest(layout=layout), TemporaryDirectory() as folder:
                expected = np.zeros((self.n_atoms, 3))
                expected[indices] = local
                Path(folder, "rep-struct-list").mkdir()
                self.exciter.combine_modes(
                    1, local[None], folder, self.universe, atom_indices=indices,
                )
                written = self.read_vector(Path(folder, "rep-struct-list", "rep1_vector.vec"))
                assert_array_equal(written, expected)

    def test_compact_writer_rejects_missing_or_invalid_indices(self):
        local = np.ones((2, 3))
        for indices in (None, [1], [1, 1], [-1, 2], [1, self.n_atoms], [1.0, 2.0]):
            with self.subTest(indices=indices), TemporaryDirectory() as folder:
                target = Path(folder, "direction.vec")
                with self.assertRaises(ValueError):
                    self.exciter._write_vector(
                        local, str(target), self.universe, atom_indices=indices,
                    )
                self.assertFalse(target.exists())

    def test_two_harmonized_updates_preserve_indices_and_velocity_support(self):
        active = [11]
        search = [11, 13, 15]
        coords = np.zeros((self.n_atoms, 3))
        coords[self.heavy_indices] = [[0., 0., 0.], [2., 0., 0.], [0., 1., 0.],
                                     [0., 0., 3.], [1., 2., 3.]]
        basis = np.zeros((3, 5, 3))
        basis[np.arange(3), np.arange(3), 0] = 1.
        rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        reverse = np.arange(4, -1, -1)

        for beta in (0., 0.1):
            with self.subTest(beta=beta), TemporaryDirectory() as folder, chdir(folder):
                runner = SimulationRunner.__new__(SimulationRunner)
                runner.args = SimpleNamespace(
                    model="HEAVY", recalc=True, recalc_method="harmonized",
                    subspace_alpha=1., subspace_beta=beta, subspace_beta_count=1,
                )
                runner.console = self.console
                runner.n_atoms = self.n_atoms
                runner.energy = 0.125
                runner.mode_exciter = self.exciter
                runner.sys_coor = self.universe
                runner._ref_universe = Mock()
                runner._ref_universe.select_atoms.return_value.ix = self.enm_indices
                runner._enm_basis_modes = basis[:1].copy()
                runner._enm_reservoir_modes = basis.copy()
                runner._enm_basis_ref_pos_nm = coords * 0.1
                runner._cntrl_vec = np.zeros_like(coords)
                runner._cntrl_vec[self.heavy_indices] = basis[0]

                previous_frame = np.eye(3)
                for count, frame in enumerate((rotation, rotation.T), start=2):
                    base = f"step_{count}"
                    directory = Path(f"{base}_enm")
                    directory.mkdir()
                    prefix = directory / f"{base}_heavy"
                    vectors = basis @ frame
                    if beta:
                        # Store in a different atom order than the excitation selection.
                        np.savez(
                            f"{prefix}_diversity_spectrum.npz", schema=2,
                            mode_numbering=MODE_NUMBERING, mode_numbers=search,
                            column_indices=np.asarray(search) - 1,
                            atom_input_indices=self.heavy_rows[reverse],
                            modes=vectors[:, reverse], stiffness=np.diag([1., 2., 3.]),
                        )
                    else:
                        Path(f"{prefix}_mode_numbering.txt").write_text(MODE_NUMBERING)
                        for label, vector in zip(search, vectors):
                            xyz = np.zeros((len(self.enm_indices), 3))
                            xyz[self.heavy_rows] = vector
                            lines = [str(len(xyz)), f"Normal Mode {label}"]
                            lines.extend(f"C {x} {y} {z}" for x, y, z in xyz)
                            Path(f"{prefix}_mode_{label}.xyz").write_text("\n".join(lines) + "\n")

                    runner._curr_pos_nm = (coords @ frame + count) * 0.1
                    runner._cntrl_vec = runner._cntrl_vec @ previous_frame.T @ frame
                    previous_frame = frame
                    runner._transport_q_through_enm_subspace(
                        1, count, active, search, count, base, self.heavy_indices, self.masses,
                    )
                    q = runner._cntrl_vec
                    v = runner._exc_vel_akma
                    assert_array_equal(q[self.outside], 0.)
                    assert_array_equal(v[self.outside], 0.)
                    expected = vectors[0] + beta * vectors[1]
                    expected /= np.linalg.norm(expected)
                    assert_allclose(np.abs(q[self.heavy_indices]), np.abs(expected), atol=1e-13)
                    assert_allclose(np.sqrt(self.masses[:, None]) * v[self.heavy_indices],
                                    np.sqrt(2 * runner.energy) * q[self.heavy_indices], atol=1e-13)
                    assert_allclose(self.read_vector(f"cntrl_vector.vec.{count}"), q, atol=1e-7)
                    assert_allclose(self.read_vector(f"excitation.vel.{count}"), v, atol=1e-7)
                    assert_allclose(runner._enm_basis_ref_pos_nm, runner._curr_pos_nm)
                    assert_allclose(np.abs(runner._enm_basis_modes), np.abs(vectors[:1]), atol=1e-13)
                    if beta:
                        assert_allclose(np.abs(runner._enm_reservoir_modes), np.abs(vectors), atol=1e-13)
