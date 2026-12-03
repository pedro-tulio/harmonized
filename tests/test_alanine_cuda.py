"""Opt-in CUDA integration test using the equilibrated alanine input directory."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pyadmd.io.checkpoints import file_digest, latest_checkpoint, verify_checkpoint
from pyadmd.io.dcd import replica_dcd_segments
from pyadmd.simulation.engine import OpenMMSimulationEngine
from tutorial import alanine_cuda


INPUTS = os.environ.get("PYADMD_ALANINE_INPUTS")


@unittest.skipUnless(INPUTS, "Set PYADMD_ALANINE_INPUTS to run the CUDA integration test")
class AlanineCudaTests(unittest.TestCase):
    def test_recalculation_checkpoint_and_interrupted_replay(self):
        inputs = Path(INPUTS).resolve()
        runner_cls = alanine_cuda.runner.SimulationRunner
        run = runner_cls.run_simulation
        cycle = OpenMMSimulationEngine.run_cycle
        active = None
        stop = None
        observed = {}

        def capture_runner(simulation, *args, **kwargs):
            nonlocal active
            active = simulation
            self.assertEqual((active.globfreq, active.cos_alpha), (.5, .5))
            self.assertEqual(active.args.q_rotation_threshold, 5.)
            active.args.full_ener = True
            return run(simulation, *args, **kwargs)

        def controlled_geometry(engine, n_steps, *, rep, loop):
            if loop == stop:
                raise InterruptedError("Test interruption after speculative outputs")
            positions, velocities, box = cycle(engine, n_steps, rep=rep, loop=loop)
            if loop in (2, 11):
                # Inject a displacement opposite to Q into the controller's
                # observation. The native CUDA context remains unperturbed.
                selection = active._enm_selection_atoms()
                indices = selection.ix
                masses = selection.masses
                positions = positions.copy()
                positions[indices] = (active._correc_ref_pos_nm[indices]
                                      - .085 * np.sqrt(masses.sum() / masses[:, None])
                                      * active._cntrl_vec[indices])
                observed[loop] = positions[indices] * 10.
            return positions, velocities, box

        def launch(out, time, resume=False):
            argv = ["alanine_cuda", "--inputs", str(inputs), "--out", str(out), "--time", str(time), "--run-replicas", "13"]
            if resume:
                argv.append("--resume")
            else:
                argv.extend(["--num-combinations", "13"])
            with patch.object(sys, "argv", argv), patch.object(runner_cls, "run_simulation", capture_runner), \
                    patch.object(OpenMMSimulationEngine, "run_cycle", controlled_geometry):
                alanine_cuda.main()

        def validate_hessian(spectrum, masses):
            self.assertEqual(float(spectrum["cutoff_ang"]), 8.0)
            self.assertEqual(float(spectrum["spring_scale"]), 1.0)
            self.assertEqual(spectrum["modes_mass_weighted"].shape, (30, 30))
            self.assertEqual(np.count_nonzero(abs(spectrum["eigenvalues"]) < 1e-10), 6)
            x = spectrum["positions_ang"]
            delta = x[:, None] - x[None, :]
            distance = np.linalg.norm(delta, axis=2)
            i, j = np.where(np.triu(distance <= 8, k=1))
            assert_array_equal(spectrum["contacts"], np.column_stack((i, j)))
            assert_array_equal(spectrum["distances_ang"], distance[i, j])
            self.assertTrue(np.any(distance[i, j] < 2))
            # Independently assemble the PDBMAT blocks at this geometry.
            hessian = np.zeros((30, 30))
            for a, b in zip(i, j):
                first, second = slice(3*a, 3*a+3), slice(3*b, 3*b+3)
                block = np.outer(delta[a, b], delta[a, b]) / distance[a, b]**2
                hessian[first, first] += block
                hessian[second, second] += block
                hessian[first, second] -= block
                hessian[second, first] -= block
            assert_allclose(spectrum["hessian_reduced"], hessian, atol=2e-15)
            scale = np.repeat(1 / np.sqrt(masses), 3)
            weighted = hessian * scale[:, None] * scale
            assert_allclose(np.linalg.eigvalsh(weighted), spectrum["eigenvalues"], atol=2e-15)

        def validate_spectrum(path, initial, cycle):
            with np.load(path) as new:
                assert_array_equal(new["enm_masses"], initial["masses_da"])
                assert_array_equal(new["mode_numbers"], np.arange(7, 28))
                assert_array_equal(new["column_indices"], np.arange(6, 27))
                self.assertEqual(str(new["stiffness_units"]), str(initial["eigenvalue_units"]))
                assert_array_equal(new["positions_ang"], observed[cycle])
                self.assertFalse(np.array_equal(new["positions_ang"], initial["positions_ang"]))
                assert_array_equal(new["stiffness"], np.diag(new["eigenvalues"][6:27]))
                validate_hessian(new, new["enm_masses"])

        with TemporaryDirectory() as tmp:
            seed, clean, replay = (Path(tmp) / name for name in ("seed", "clean", "replay"))
            launch(seed, 1)
            first = latest_checkpoint(seed / "rep13")
            self.assertEqual(verify_checkpoint(first)["cycle"], 10)
            self.assertGreater(json.loads((first / "correction_state.json").read_text())["cnt"], 1)
            with np.load(seed / "initial_enm.npz") as initial:
                assert_array_equal(initial["positions_ang"],
                                   active._init_state.positions_nm[initial["system_indices"]] * 10.)
                assert_array_equal(initial["masses_da"], active.sys_mass[initial["system_indices"]])
                validate_hessian(initial, initial["masses_da"])
                validate_spectrum(seed / "rep13/step_2_enm/step_2_heavy_diversity_spectrum.npz", initial, 2)

            vector = seed / "rep-struct-list/rep13_vector.vec"
            digest = file_digest(vector)
            argv = ["alanine_cuda", "--inputs", str(inputs), "--out", str(seed), "--prepare-only",
                    "--run-replicas", "13"]
            with patch.object(sys, "argv", argv), patch.object(
                alanine_cuda.ModeExciter, "generate_factors",
                side_effect=AssertionError("The existing CUDA ensemble must not be regenerated"),
            ):
                alanine_cuda.main()
            self.assertEqual(file_digest(vector), digest)
            self.assertEqual(file_digest(seed / "rep13/pff_vector.vec"), digest)

            shutil.copytree(seed, clean)
            shutil.copytree(seed, replay)
            launch(clean, 2, resume=True)
            stop = 12
            with self.assertRaises(InterruptedError):
                launch(replay, 2, resume=True)
            before = latest_checkpoint(replay / "rep13")
            self.assertEqual(verify_checkpoint(before)["cycle"], 10)
            self.assertTrue((replay / "rep13/step_11_enm/step_11_heavy_diversity_spectrum.npz").exists())
            # Also simulate a torn write to a speculative stdout-independent journal.
            with (replay / "rep13/q_rotation.csv").open("ab") as stream:
                stream.write(b"12,partial")
            stop = None
            launch(replay, 2, resume=True)

            a, b = clean / "rep13", replay / "rep13"
            with np.load(seed / "initial_enm.npz") as initial:
                validate_spectrum(b / "step_11_enm/step_11_heavy_diversity_spectrum.npz", initial, 11)
            checkpoints = [latest_checkpoint(directory) for directory in (a, b)]
            for checkpoint in checkpoints:
                self.assertEqual(verify_checkpoint(checkpoint)["cycle"], 20)
            for filename in verify_checkpoint(checkpoints[0])["sha256"]:
                if filename.startswith("_state") or filename in ("checkpoint.chk", "correction_state.json"):
                    self.assertEqual((checkpoints[0] / filename).read_bytes(),
                                     (checkpoints[1] / filename).read_bytes(), filename)

            for filename in ("q_rotation.csv", "subspace_overlap.csv", "subspace_candidates.csv",
                             "subspace_diversity.csv", "rep13_ener_decomp.log",
                             "vp-proj.out", "ek-proj.out", "coor-proj.out", "rms-proj.out"):
                self.assertEqual((a / filename).read_bytes(), (b / filename).read_bytes(), filename)
            self.assertEqual([int(row["cycle"]) for row in csv.DictReader((b / "q_rotation.csv").read_text().splitlines())],
                             list(range(1, 21)))
            with (b / "rep13.log").open() as stream:
                header = stream.readline()
                self.assertTrue(header.startswith('#"Step"'))
                self.assertEqual([int(row.split(",")[0]) for row in stream], list(range(50, 1001, 50)))
            for kind in ("full", "molecular"):
                a_segments = replica_dcd_segments(a, 13, kind)
                b_segments = replica_dcd_segments(b, 13, kind)
                for (a_path, first, n), (b_path, other_first, other_n) in zip(a_segments, b_segments, strict=True):
                    self.assertEqual((first, n), (other_first, other_n))
                    with mda.coordinates.DCD.DCDReader(str(a_path)) as ra, \
                            mda.coordinates.DCD.DCDReader(str(b_path)) as rb:
                        for fa, fb in zip(ra, rb, strict=True):
                            assert_array_equal(fa.positions, fb.positions)
                            assert_array_equal(fa.dimensions, fb.dimensions)


@unittest.skipUnless(os.environ.get("PYADMD_ALANINE_STUDY_INPUTS"),
                     "Set PYADMD_ALANINE_STUDY_INPUTS to test sealed controlled protocols on CUDA")
class AlanineStudyTests(unittest.TestCase):
    def test_protocols_on_isolated_historical_ensemble(self):
        from contextlib import ExitStack
        from pyadmd.modes import diversity

        cuda = alanine_cuda
        runner = cuda.runner.SimulationRunner
        original_run = runner.run_simulation
        original_cycle = OpenMMSimulationEngine.run_cycle
        original_set = OpenMMSimulationEngine.set_velocities
        source = Path(os.environ["PYADMD_ALANINE_STUDY_INPUTS"]).resolve()
        manifest_path = Path("rep-struct-list/ensemble.json")
        manifest = json.loads((source / manifest_path).read_text())
        paths = [manifest_path, *map(Path, manifest["dependencies"]),
                 *(manifest_path.parent / name for name in manifest["sha256"])]
        before = {name: file_digest(source / name) for name in paths}
        spectra = {}
        recalculated = {}
        prefixes = {}
        dcd_prefixes = {}
        with TemporaryDirectory() as tmp:
            for protocol in cuda.PROTOCOLS:
                with self.subTest(protocol=protocol):
                    out = Path(tmp) / protocol
                    for name in paths:
                        copy = out / name
                        copy.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source / name, copy)
                    plan = dict(energy_kcal_mol=.1875, time_ps=250, q_rotation_deg=5.,
                                replicas=[13], ensemble_manifest_sha256=before[manifest_path])
                    if protocol != "full":
                        plan["requested_protocol"] = cuda.STUDY_PROTOCOLS[protocol]
                    (out / ("pilot-plan.json" if protocol == "full" else "study-plan.json")).write_text(json.dumps(plan))
                    active = None
                    reinjections = []
                    native_prefix = []
                    observed_loop = None
                    fixed = protocol in ("rigid-q-only", cuda.CORRECTED_RIGID_PROTOCOL)

                    def capture(simulation, *args):
                        nonlocal active
                        active = simulation
                        return original_run(simulation, *args)

                    def geometry(engine, n_steps, *, rep, loop):
                        nonlocal observed_loop
                        observed_loop = loop
                        pos, vel, box = original_cycle(engine, n_steps, rep=rep, loop=loop)
                        sel = active._enm_selection_atoms()
                        if loop <= 4:
                            native_prefix.append(tuple(np.array(a, copy=True) for a in (pos, vel, box)))
                        if loop == 5:
                            theta = np.deg2rad(12.)
                            rotation = np.array([[np.cos(theta), -np.sin(theta), 0.],
                                                 [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])
                            pos = active._init_pos_nm @ rotation
                            vel = np.zeros_like(vel)
                        if loop == 6:
                            pos = active._init_pos_nm.copy()
                            pos[sel.ix] -= (.085 * np.sqrt(sel.masses.sum() / sel.masses[:, None])
                                            * active._cntrl_vec[sel.ix])
                        return pos, vel, box

                    def set_velocities(engine, velocities):
                        reinjections.append((observed_loop, velocities.copy()))
                        return original_set(engine, velocities)

                    argv = ["alanine_cuda", "--inputs", str(out / "inputs"), "--out", str(out),
                            "--time", "1", "--energy", ".1875", "--protocol", protocol,
                            "--run-replicas", "13"]
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(sys, "argv", argv))
                        stack.enter_context(patch.object(runner, "run_simulation", capture))
                        stack.enter_context(patch.object(OpenMMSimulationEngine, "run_cycle", geometry))
                        stack.enter_context(patch.object(OpenMMSimulationEngine, "set_velocities", set_velocities))
                        stack.enter_context(patch.object(cuda.ModeExciter, "generate_factors",
                                                         side_effect=AssertionError("Historical vectors are sealed")))
                        alpha = stack.enter_context(patch.object(cuda.runner, "harmonize_and_transport",
                                                                 wraps=cuda.runner.harmonize_and_transport))
                        beta = stack.enter_context(patch.object(cuda.runner, "harmonize_with_diversity",
                                                                wraps=cuda.runner.harmonize_with_diversity))
                        alpha_in_beta = stack.enter_context(patch.object(
                            diversity, "harmonize_and_transport", wraps=diversity.harmonize_and_transport))
                        if fixed:
                            for method in ("_correct_excitation_direction", "_recompute_enm_modes",
                                           "_initialize_enm_subspace"):
                                stack.enter_context(patch.object(runner, method,
                                                                 side_effect=AssertionError(method)))
                        cuda.main()
                    rep = out / "rep13"
                    checkpoint = verify_checkpoint(latest_checkpoint(rep))
                    self.assertEqual(checkpoint["step"], 500)
                    self.assertEqual(checkpoint["settings"]["energy"], .1875)
                    self.assertEqual(active.args.q_rotation_threshold, 5.)
                    self.assertEqual(active.args.fixed, fixed)
                    self.assertTrue(reinjections)
                    rotations = list(csv.DictReader((rep / "q_rotation.csv").read_text().splitlines()))
                    rotation = rotations[4]
                    self.assertEqual(len(native_prefix), 4)
                    prefixes[protocol] = (native_prefix, rotations[:4], (rep / "ek-proj.out").read_text().splitlines()[:4])
                    if protocol == cuda.CORRECTED_RIGID_PROTOCOL:
                        self.assertEqual(checkpoint["settings"]["parameters"]["excitation_convention"],
                                         cuda.MASS_WEIGHTED_CONVENTION)
                        mass = active._enm_selection_atoms().masses[:, None]
                        q = active._q_rotation.q_reference
                        v = active._excite_control_vector(q, .1875, mass[:, 0])
                        assert_allclose(v * np.sqrt(mass), np.sqrt(2 * .1875) * q)
                    self.assertEqual(rotation["event"], "reoriented")
                    self.assertGreater(float(rotation["angle_deg"]), 5.)
                    self.assertEqual(reinjections[0][1].shape, (2269, 3))
                    forced = [velocities for loop, velocities in reinjections if loop == 5]
                    self.assertEqual(len(forced), 1)
                    if protocol == cuda.CORRECTED_RIGID_PROTOCOL:
                        from pyadmd.constants import AKMA_VEL_TO_NM_PS

                        sel = active._enm_selection_atoms()
                        physical = forced[0][sel.ix] / AKMA_VEL_TO_NM_PS
                        assert_allclose(.5 * np.sum(sel.masses[:, None] * physical**2), .1875)
                        self.assertEqual(np.count_nonzero(np.delete(forced[0], sel.ix, axis=0)), 0)
                    prefix = []
                    for filename in ("rep13.dcd", "rep13_molecule.dcd"):
                        with mda.coordinates.DCD.DCDReader(str(rep / filename)) as reader:
                            prefix.append(np.array([reader[j].positions.copy() for j in range(4)]))
                    dcd_prefixes[protocol] = prefix
                    self.assertEqual(file_digest(rep / "pff_vector.vec"), before[Path("rep-struct-list/rep13_vector.vec")])
                    self.assertEqual({name: file_digest(out / name) for name in paths}, before)
                    self.assertEqual(bool(alpha.call_count), protocol == "alpha-only")
                    self.assertEqual(bool(beta.call_count), protocol == "full")
                    self.assertEqual(alpha_in_beta.call_count, beta.call_count)
                    self.assertEqual((rep / "subspace_diversity.csv").exists(), protocol == "full")
                    if not fixed:
                        with np.load(rep / "subspace_initial_enm/subspace_initial_heavy_diversity_spectrum.npz") as spectrum:
                            spectra[protocol] = {k:spectrum[k] for k in ("positions_ang", "eigenvalues", "contacts",
                                                                          "hessian_reduced", "enm_masses")}
                        with np.load(rep / "step_6_enm/step_6_heavy_diversity_spectrum.npz") as spectrum:
                            recalculated[protocol] = {k: spectrum[k] for k in spectra[protocol]}
                            self.assertEqual(float(spectrum["cutoff_ang"]), 8.)
                            self.assertFalse(np.array_equal(spectrum["positions_ang"], spectra[protocol]["positions_ang"]))
                    else:
                        self.assertFalse(list(rep.glob("*_enm")))
                        self.assertEqual(json.loads((latest_checkpoint(rep)/"correction_state.json").read_text())["cnt"], 1)
                    resumed = [*argv, "--resume"]
                    resumed[resumed.index("--time")+1] = "2"
                    with patch.object(sys, "argv", resumed):
                        cuda.main()
                    self.assertEqual(verify_checkpoint(latest_checkpoint(rep))["step"], 1000)
        native, rotations, energy = prefixes["full"]
        for protocol in ("alpha-only", cuda.CORRECTED_RIGID_PROTOCOL):
            other, other_rotations, other_energy = prefixes[protocol]
            for left, right in zip(native, other, strict=True):
                for x, y in zip(left, right, strict=True):
                    assert_array_equal(x, y)
            self.assertEqual(rotations, other_rotations)
            self.assertEqual(energy, other_energy)
            for left, right in zip(dcd_prefixes["full"], dcd_prefixes[protocol], strict=True):
                assert_array_equal(left, right)
        self.assertFalse(np.array_equal(native[0][0], prefixes["rigid-q-only"][0][0][0]))
        for key in spectra["full"]:
            assert_array_equal(spectra["full"][key], spectra["alpha-only"][key])
            assert_array_equal(recalculated["full"][key], recalculated["alpha-only"][key])
        self.assertEqual({name: file_digest(source / name) for name in paths}, before)
