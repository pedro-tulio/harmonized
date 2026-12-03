import json
from contextlib import chdir
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array

from pyadmd.console import ConsoleConfig
from pyadmd.enm.calculator import ENMCalculator
from pyadmd.enm.spectrum import MODE_NUMBERING, excitation_columns, excitation_mask
from pyadmd.modes.diversity import write_diversity_spectrum
from pyadmd.modes.subspace import harmonize_and_transport
from pyadmd.simulation.runner import SimulationRunner


ACTIVE = [11, 13, 15]
SEARCH = list(range(7, 28))


class PhysicalModeNumberingTests(unittest.TestCase):
    def setUp(self):
        self.calculator = ENMCalculator(ConsoleConfig())
        self.eigenvalues = np.r_[np.zeros(6), np.arange(1., 25.)]
        # Reverse the diagonal so indexing a row by its physical label would fail.
        self.hessian = np.diag(self.eigenvalues[::-1])

    def test_dense_and_sparse_alanine_spectra_retain_all_30_columns(self):
        for hessian in (self.hessian, csr_array(self.hessian)):
            with self.subTest(kind=type(hessian).__name__):
                frequency, modes, values = self.calculator.compute_normal_modes(hessian)
                assert_array_equal(values, self.eigenvalues)
                assert_allclose(self.hessian @ modes, modes * values)
                assert_allclose(modes.T @ modes, np.eye(30), atol=1e-14)
                assert_array_equal(frequency[:6], np.zeros(6))
                self.assertEqual(frequency[29], np.sqrt(24.))
                assert_array_equal(excitation_columns(ACTIVE, values), [10, 12, 14])
                assert_array_equal(excitation_columns(SEARCH, values), np.arange(6, 27))

    def test_instability_and_extra_null_preserve_their_columns(self):
        expected = np.r_[-0.25, np.zeros(6), 8e-10, np.arange(1., 23.)]
        frequency, modes, values = self.calculator.compute_normal_modes(np.diag(expected))
        assert_array_equal(values, expected)
        assert_array_equal(excitation_mask(values), np.arange(30) >= 8)
        self.assertTrue(np.isnan(frequency[0]))
        assert_array_equal(frequency[1:8], np.zeros(7))
        assert_allclose(np.diag(expected) @ modes, modes * values)
        for label in (1, 6, 7, 8):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, rf'{label} \(eigenvalue'):
                excitation_columns([label], values)
        assert_array_equal(excitation_columns([9, 11, 30], values), [8, 10, 29])
        with self.assertRaisesRegex(ValueError, "1..30"):
            excitation_columns([31], values)

    def test_partial_sparse_prefix_keeps_signed_order(self):
        values = np.r_[-3., np.linspace(-1e-12, 1e-12, 6), np.arange(1., 64.)]
        _, _, actual = self.calculator.compute_normal_modes(
            csr_array(np.diag(values)), n_modes=4, minimum_columns=14,
        )
        assert_allclose(actual, values[:14], atol=1e-13)

    def test_explicit_cutoff_reaches_initial_fallback_and_all_recalculations(self):
        runner = SimulationRunner.__new__(SimulationRunner)
        runner.console = self.calculator.console
        runner.psffile = "protein.psf"
        runner.input_dir = "."
        runner._curr_pos_nm = np.zeros((5, 3))
        indices = np.arange(5)
        runner._enm_selection_atoms = Mock(return_value=SimpleNamespace(ix=indices, masses=np.ones(5)))
        runner._transport_q_through_enm_subspace = Mock()
        runner._generate_new_excitation_vector = Mock()
        runner._enm_base_name = Mock(return_value="missing")
        basis = np.eye(15)[:3].reshape(3, 5, 3)
        runner._read_enm_basis = Mock(side_effect=[FileNotFoundError(), basis[:1]])
        runner._read_diversity_spectrum = Mock(return_value=(basis, np.eye(3)))
        runner.args = SimpleNamespace(model="CA", recalc=True, recalc_method="harmonized",
                                      subspace_search_modes="7,8,9", subspace_beta=0., cutoff=8.)
        with patch("pyadmd.simulation.runner.ENMCalculator") as calculator, patch(
                "pyadmd.simulation.runner.write_diversity_spectrum") as spectrum:
            native = calculator.return_value.compute_enm
            runner._initialize_enm_subspace([7], indices)
            self.assertEqual(native.call_args.kwargs["cutoff"], 8.)
            for method in ("harmonized", "random"):
                runner.args.recalc_method = method
                runner._recompute_enm_modes_impl(1, 2, [7], 2)
                self.assertEqual(native.call_args.kwargs["cutoff"], 8.)
            runner.args.recalc_method = "harmonized"
            runner.args.subspace_beta = .1
            runner._initialize_enm_subspace([7], indices)
            self.assertEqual(spectrum.call_args.kwargs["cutoff"], 8.)
            runner._recompute_enm_modes_impl(1, 2, [7], 2)
            self.assertEqual(spectrum.call_args.kwargs["cutoff"], 8.)

    def test_exports_keep_physical_labels_at_initialization_and_recalculation(self):
        atoms = [
            SimpleNamespace(index=i, name=f"C{i}", residue=SimpleNamespace(index=0),
                            element=SimpleNamespace(symbol="C"))
            for i in range(10)
        ]
        topology = Mock()
        topology.atoms.side_effect = lambda: iter(atoms)
        topology.getNumAtoms.return_value = 10
        topology.enm_input_indices = np.arange(10)
        topology.enm_input_size = 10
        system = Mock()
        system.getNumParticles.return_value = 10
        system.getParticleMass.return_value.value_in_unit.return_value = 12.
        self.calculator.create_system = Mock(return_value=(system, topology, None))
        self.calculator.hessian_enm = Mock(return_value=self.hessian)
        self.calculator.mass_weight_hessian = Mock(return_value=self.hessian)
        self.calculator.write_nm_trajectories = Mock()
        solve = self.calculator.compute_normal_modes
        self.calculator.compute_normal_modes = lambda h, **kw: solve(h, **{**kw, "use_gpu": False})
        reference = Mock()
        reference.select_atoms.return_value.ix = np.arange(10)
        reference.select_atoms.return_value.n_atoms = 10
        runner = SimulationRunner.__new__(SimulationRunner)
        runner.args = SimpleNamespace(model="HEAVY")
        runner._ref_universe = reference
        runner.n_atoms = 10
        with tempfile.TemporaryDirectory() as folder, patch(
            "pyadmd.enm.calculator.make_reference_universe", return_value=reference
        ), patch("pyadmd.io.state.make_reference_universe", return_value=reference), patch(
            "openmm.app.PDBFile", return_value=SimpleNamespace(topology=topology)
        ):
            for name in ("state", "step_1718"):
                labels = ACTIVE if name == "state" else SEARCH
                self.calculator.compute_enm(np.zeros((10, 3)), name, "heavy", labels, folder, "test.psf")
                basis = runner._read_enm_basis(name, labels, folder, np.arange(10))
                expected = np.eye(30)[30 - np.array(labels)]
                assert_allclose(np.abs(basis.reshape(len(labels), -1)), expected)
                for label in labels:
                    xyz = Path(folder, f"{name}_enm", f"{name}_heavy_mode_{label}.xyz")
                    self.assertIn(f"Normal Mode {label},", xyz.read_text())

            for name in ("subspace_initial", "step_1718"):
                path = write_diversity_spectrum(
                    self.calculator, np.zeros((10, 3)), name, "heavy", SEARCH, folder, "test.psf"
                )
                with chdir(folder):
                    loaded, stiffness = runner._read_diversity_spectrum(name, SEARCH, np.arange(10))
                assert_allclose(np.abs(loaded.reshape(21, -1)), np.eye(30)[30 - np.array(SEARCH)])
                assert_allclose(stiffness, np.diag(self.eigenvalues[6:27]))
                with np.load(path, allow_pickle=False) as spectrum:
                    self.assertEqual(str(spectrum["mode_numbering"]), MODE_NUMBERING)
                    assert_array_equal(spectrum["mode_numbers"], SEARCH)
                    assert_array_equal(spectrum["column_indices"], np.arange(6, 27))
                    modes = spectrum["modes"].reshape(21, -1)
                    assert_allclose(np.abs(modes), np.eye(30)[30 - np.array(SEARCH)])
                    assert_allclose(spectrum["stiffness"], np.diag(self.eigenvalues[6:27]))
                    positions = [SEARCH.index(label) for label in ACTIVE]
                    assert_allclose(np.abs(modes[positions]), np.eye(30)[[19, 17, 15]])

    def test_restricted_search_coefficients_reconstruct_matched_directions(self):
        coords = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
        old = np.eye(12)[:1].reshape(1, 4, 3)
        search = (np.eye(12)[:2] * np.array([2., 3.])[:, None]).reshape(2, 4, 3)
        result = harmonize_and_transport(old, search, old[0], coords, coords)
        matched = result.matching_coefficients.T @ search.reshape(2, -1)
        assert_allclose(np.abs(matched), old.reshape(1, -1), atol=1e-14)

    def test_legacy_state_refused_before_opening_arrays(self):
        runner = SimulationRunner.__new__(SimulationRunner)
        runner.args = SimpleNamespace(model="HEAVY")
        with patch("builtins.open", mock_open(read_data=json.dumps({
            "cycle": 200, "cnt": 1, "qrms_correc": 0.5,
        }))), patch("numpy.load") as load:
            with self.assertRaisesRegex(ValueError, "no verified physical mode numbering"):
                runner._load_correction_state()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
