"""Static ENM checks on a five-residue protein fixture."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from openmm import unit

from pyadmd.console import ConsoleConfig
from pyadmd.enm.calculator import ENMCalculator


def write_protein(path, missing_ca=None):
    """Write a nonplanar ALA fixture with short contacts and a cutoff boundary."""
    centers = [[0., 0., 0.], [2.6, 0., 0.], [4.2, 2.5, 0.],
               [5.9, 1., 2.7], [8.3, 2.6, 2.]]
    atoms = [("N", [-.9, .3, 0.]), ("CA", [0., 0., 0.]), ("C", [.8, .8, .1]),
             ("O", [1.1, 1.3, .6]), ("CB", [.1, -.7, 1.1]), ("HB1", [.4, -.9, 1.8])]
    serial = 0
    with path.open("w") as stream:
        for residue, center in enumerate(centers, start=1):
            for name, offset in atoms:
                if residue == missing_ca and name == "CA":
                    continue
                x, y, z = np.add(center, offset)
                serial += 1
                stream.write(f"ATOM  {serial:5d} {name:>4} ALA A{residue:4d}    "
                             f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {name[0]:>2}\n")
        stream.write("END\n")


def pdbmat_blocks(x, contacts, spring):
    """Independent pair-block construction following PDBMAT's kij / dist²."""
    matrix = np.zeros((x.size, x.size))
    for i, j in contacts:
        delta = x[i] - x[j]
        block = (spring / np.dot(delta, delta)) * np.outer(delta, delta)
        a, b = slice(3*i, 3*i+3), slice(3*j, 3*j+3)
        matrix[a, a] += block
        matrix[b, b] += block
        matrix[a, b] -= block
        matrix[b, a] -= block
    return matrix


class TirionProteinTests(unittest.TestCase):
    def test_native_networks_match_pdbmat_blocks_for_shared_contacts(self):
        spring = 1.7
        calc = ENMCalculator(ConsoleConfig())
        with TemporaryDirectory() as folder:
            path = Path(folder, "protein.pdb")
            write_protein(path)
            for model, lower, count in (("ca", 2.9, 5), ("heavy", 2., 25)):
                with self.subTest(model=model):
                    system, topology, positions = calc.create_system(
                        str(path), model_type=model, cutoff=8.,
                        spring_constant=spring, output_prefix=str(Path(folder, model)))
                    x = positions.value_in_unit(unit.nanometer)
                    x = np.asarray(x)
                    self.assertEqual(len(x), count)
                    i, j = np.triu_indices(count, k=1)
                    distance = np.linalg.norm(x[i] - x[j], axis=1) * 10.
                    pure = (0. < distance) & (distance <= 8.)
                    native = pure & (distance >= lower)
                    self.assertTrue(np.any(pure & ~native))
                    self.assertTrue(np.any(distance > 8.))
                    contacts = list(zip(i[native], j[native]))
                    force = system.getForce(0)
                    bonds = [force.getBondParameters(n) for n in range(force.getNumBonds())]
                    self.assertEqual([(a, b) for a, b, _ in bonds], contacts)
                    assert_allclose([r0[0] for _, _, r0 in bonds], distance[native] * .1, atol=1e-7)

                    expected = pdbmat_blocks(x, contacts, spring)
                    got = calc.hessian_enm(system, positions)
                    assert_allclose(got.toarray(), expected + 1e-8 * np.eye(x.size), atol=4e-15)
                    pure_hessian = pdbmat_blocks(x, zip(i[pure], j[pure]), spring)
                    self.assertGreater(np.linalg.norm(pure_hessian - expected), 1.)
                    for axis in np.eye(3):
                        assert_allclose(pure_hessian @ np.tile(axis, count), 0., atol=1e-14)
                        assert_allclose(pure_hessian @ np.cross(axis, x).ravel(), 0., atol=1e-14)
                    masses = np.array([system.getParticleMass(k).value_in_unit(unit.dalton)
                                       for k in range(count)])
                    assert_allclose(masses, [a.element.mass.value_in_unit(unit.dalton) for a in topology.atoms()])
                    inverse = np.repeat(1. / np.sqrt(masses), 3)
                    weighted = calc.mass_weight_hessian(got, system).toarray()
                    assert_allclose(weighted, inverse[:, None] * got.toarray() * inverse, atol=1e-15)

    def test_ca_xyz_has_zero_rows_for_nonrepresentative_atoms(self):
        calc = ENMCalculator(ConsoleConfig())
        with TemporaryDirectory() as folder:
            path = Path(folder, "protein.pdb")
            prefix = str(Path(folder, "ca"))
            write_protein(path)
            system, topology, positions = calc.create_system(
                str(path), model_type="ca", cutoff=8., output_prefix=prefix)
            hessian = calc.mass_weight_hessian(calc.hessian_enm(system, positions), system)
            frequencies, modes, _ = calc.compute_normal_modes(hessian)
            calc.write_nm_vectors(modes, frequencies, system, topology, 7, str(path), prefix)
            exported = np.loadtxt(f"{prefix}_mode_7.xyz", skiprows=2, usecols=(1, 2, 3))
            ca_rows = np.arange(1, len(exported), 6)
            omitted = np.setdiff1d(np.arange(len(exported)), ca_rows)
            assert_array_equal(exported[omitted], 0.)
            assert_allclose(exported[ca_rows], modes[:, 6].reshape(5, 3), atol=5e-11)

    def test_missing_protein_ca_keeps_later_original_indices(self):
        calc = ENMCalculator(ConsoleConfig())
        with TemporaryDirectory() as folder:
            path = Path(folder, "missing.pdb")
            prefix = str(Path(folder, "ca"))
            write_protein(path, missing_ca=2)
            with patch("builtins.print") as messages:
                system, topology, _ = calc.create_system(str(path), model_type="ca", output_prefix=prefix)
            self.assertTrue(any("has no CA" in str(call) for call in messages.call_args_list))
            assert_array_equal(topology.enm_input_indices, [1, 12, 18, 24])
            vector = np.arange(1., 13.)
            calc.write_nm_vectors(vector[:, None], np.ones(1), system, topology, 1, str(path), prefix)
            rows = np.loadtxt(f"{prefix}_mode_1.xyz", skiprows=2, usecols=(1, 2, 3))
            expected = np.zeros((29, 3))
            expected[[1, 12, 18, 24]] = vector.reshape(-1, 3)
            assert_array_equal(rows, expected)
