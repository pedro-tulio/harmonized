"""Run the equilibrated alanine system with a full, mass-weighted Tirion ENM."""
import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np
import openmm as mm
from openmm import app, unit
from scipy.linalg import eigh

from pyadmd.console import ConsoleConfig
from pyadmd.io.checkpoints import file_digest, latest_checkpoint, verify_checkpoint
from pyadmd.io.combinations import (add_combination_options, inspect_legacy, load_ensemble,
                                    plan_replicas, publish_ensemble, require_new_ensemble,
                                    resolve_combination_options)
from pyadmd.io.state import SystemState
from pyadmd.modes.diversity import MODE_NUMBERING
from pyadmd.modes.exciter import ModeExciter
from pyadmd.simulation import runner


ACTIVE = [11, 13, 15]
RESERVOIR = list(range(7, 28))
SELECTION = "segid ADP and not name H*"
DEFAULT_ENERGY = 0.125
STUDY_ENERGY = 0.1875
CORRECTED_RIGID_PROTOCOL = "rigid-q-only-mass-weighted"
MASS_WEIGHTED_CONVENTION = runner.MASS_WEIGHTED_EXCITATION_CONVENTION
STUDY_PROTOCOLS = {
    "alpha-only": {"recalc": True, "recalc_method": "harmonized", "alpha": 0.5, "beta": 0.0},
    "rigid-q-only": {"recalc": False, "recalc_method": "harmonized", "alpha": None, "beta": 0.0},
    CORRECTED_RIGID_PROTOCOL: {
        "recalc": False, "recalc_method": "harmonized", "alpha": None, "beta": 0.0,
        "excitation_convention": MASS_WEIGHTED_CONVENTION,
    },
}
PROTOCOLS = ("full", *STUDY_PROTOCOLS)
CUTOFF_ANG = 8.0
SPRING_SCALE = 1.0  # Reduced curvature scale, without a physical energy calibration.
STIFFNESS_UNITS = "reduced spring curvature / Da"
CUDA_PROPERTIES = {"DeviceIndex": "0", "Precision": "mixed", "DeterministicForces": "true"}


def tirion_spectrum(positions_ang, masses_da):
    """Return the mass-weighted spectrum, Cartesian Hessian and reference contacts."""
    i, j = np.triu_indices(len(masses_da), k=1)
    delta = positions_ang[j] - positions_ang[i]
    distance = np.linalg.norm(delta, axis=1)
    if not np.isfinite(distance).all() or np.any(distance < 1e-10):
        raise ValueError("Nonfinite or coincident ENM reference coordinates")
    contact = distance <= CUTOFF_ANG
    i, j, distance = i[contact], j[contact], distance[contact]
    direction = delta[contact] / distance[:, None]
    # Each row maps a Cartesian displacement to its first-order spring extension.
    rows = np.arange(len(i))
    jacobian = np.zeros((len(i), len(masses_da), 3))
    jacobian[rows, i] = -direction
    jacobian[rows, j] = direction
    jacobian = jacobian.reshape(len(i), 3 * len(masses_da))
    hessian = SPRING_SCALE * (jacobian.T @ jacobian)
    inverse_mass_root = np.repeat(1 / np.sqrt(masses_da), 3)
    weighted = hessian * inverse_mass_root[:, None] * inverse_mass_root
    values, vectors = eigh(weighted)
    tolerance = 1e-10 * values[-1]
    if values[-1] <= 0 or values[0] < -tolerance or np.count_nonzero(abs(values) <= tolerance) != 6:
        raise ValueError("The ENM must have six rigid modes and a positive internal spectrum")
    # Fix the sign of each eigenvector for the seeded initial combinations.
    pivots = np.argmax(abs(vectors), axis=0)
    vectors *= np.sign(vectors[pivots, np.arange(vectors.shape[1])])
    return values, vectors, hessian, i, j, distance


def write_initial_ensemble(out, selected, coordinates, masses):
    values, modes, hessian, i, j, distances = tirion_spectrum(coordinates, masses)
    cartesian = modes / np.repeat(np.sqrt(masses), 3)[:, None]
    np.savez(out / "initial_enm.npz", positions_ang=coordinates, masses_da=masses,
             system_indices=selected.ix, eigenvalues=values, modes_mass_weighted=modes,
             modes_cartesian=cartesian, hessian_reduced=hessian,
             contacts=np.column_stack((i, j)), distances_ang=distances,
             cutoff_ang=CUTOFF_ANG, spring_scale=SPRING_SCALE,
             eigenvalue_units=STIFFNESS_UNITS)
    with (out / "contacts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system_index_i", "name_i", "system_index_j", "name_j", "r0_ang"])
        writer.writerows(zip(selected.ix[i], selected.names[i], selected.ix[j], selected.names[j], distances))

    # The harmonized runner reads Q in mass-weighted coordinates. XYZ here
    # carries that representation into the existing combination generator.
    directory = out / "inputs" / "alanine_enm"
    directory.mkdir(parents=True)
    for label in ACTIVE:
        rows = modes[:, label - 1].reshape(len(selected), 3)
        with (directory / f"alanine_heavy_mode_{label}.xyz").open("w") as stream:
            stream.write(f"{len(selected)}\nMass-weighted Q basis, physical mode {label}\n")
            for name, vector in zip(selected.names, rows):
                stream.write(name + " " + " ".join(f"{v:.17g}" for v in vector) + "\n")
    return sorted(directory.glob("*.xyz"))



def ensemble_metadata(inputs, count, seed, indices, masses):
    protocol = {
        "cutoff_ang": CUTOFF_ANG, "spring_scale": SPRING_SCALE, "stiffness_units": STIFFNESS_UNITS,
        "temperature_kelvin": 300.0, "cuda_properties": CUDA_PROPERTIES,
        "input_sha256": {name: file_digest(inputs / name)
                         for name in ("system.xml", "state.xml", "solvated.psf", "equilibrated.pdb")},
    }
    metadata = {
        "count": count, "seed": seed, "modes": ACTIVE, "model": "heavy",
        "atom_indices": indices.tolist(), "atom_count": len(masses), "masses_da": masses.tolist(),
        "enm_protocol": "tirion-mass-weighted", "cutoff": CUTOFF_ANG, "rtb": False,
        "spring_scale": SPRING_SCALE, "search_modes": RESERVOIR, "input_sha256": protocol["input_sha256"],
    }
    return protocol, metadata



def validate_energy(out, energy, replicas, *, protocol="full", time=None):
    """Bind a pilot to its prepared ensemble and reject cross-energy checkpoints."""
    plan_path = out / "pilot-plan.json"
    study_path = out / "study-plan.json"
    if study_path.is_file() or protocol != "full":
        if not study_path.is_file() or plan_path.exists() or protocol == "full":
            raise ValueError("Protocol requires its dedicated controlled-study directory")
        plan = json.loads(study_path.read_text())
        if (plan["requested_protocol"] != STUDY_PROTOCOLS[protocol]
                or energy != STUDY_ENERGY or plan["energy_kcal_mol"] != energy
                or plan["time_ps"] != 250 or (time is not None and time > plan["time_ps"])
                or plan["q_rotation_deg"] != 5.0
                or not set(replicas).issubset(plan["replicas"])
                or file_digest(out / "rep-struct-list/ensemble.json") != plan["ensemble_manifest_sha256"]):
            raise ValueError("Energy, protocol, duration, replicas or ensemble differs from the study plan")
    elif plan_path.is_file():
        plan = json.loads(plan_path.read_text())
        if (plan["energy_kcal_mol"] != energy
                or not set(replicas).issubset(plan["replicas"])
                or file_digest(out / "rep-struct-list/ensemble.json") != plan["ensemble_manifest_sha256"]):
            raise ValueError("Energy, replica selection or ensemble differs from the pilot plan")
    elif energy != DEFAULT_ENERGY:
        raise ValueError("A non-default energy requires a dedicated prepared pilot directory")
    for replica in replicas:
        checkpoint = latest_checkpoint(out / f"rep{replica}")
        if checkpoint is not None:
            settings = verify_checkpoint(checkpoint)["settings"]
            if settings["energy"] != energy:
                raise ValueError(f"Excitation energy differs from the checkpoint for replica {replica}")
            parameters = settings.get("parameters", {})
            if parameters.get("study_protocol", "full") != protocol:
                raise ValueError(f"Protocol differs from the checkpoint for replica {replica}")
            if (protocol == CORRECTED_RIGID_PROTOCOL
                    and parameters.get("excitation_convention") != MASS_WEIGHTED_CONVENTION):
                raise ValueError(f"Excitation convention differs from the checkpoint for replica {replica}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument("--prepare-only", action="store_true")
    duration.add_argument("--validate-combinations", action="store_true")
    duration.add_argument("--time", type=int, help="Target total duration in ps")
    parser.add_argument("--resume", action="store_true", help="Continue existing CUDA checkpoints in --out")
    add_combination_options(parser, validation=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--energy", type=float, default=DEFAULT_ENERGY, metavar="KCAL/MOL",
                        help="Target projected kinetic energy (default: 0.125 kcal/mol)")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="full")
    args = parser.parse_args()
    if not np.isfinite(args.energy) or args.energy <= 0:
        parser.error("--energy must be finite and positive")
    resolve_combination_options(parser, args, default=24, root=args.out.resolve())
    if args.time is not None and args.time <= 0:
        parser.error("--time must be positive")

    if args.resume and args.time is None:
        parser.error("--resume requires --time")

    inputs, out = args.inputs.resolve(), args.out.resolve()
    validate_energy(out, args.energy, args.run_replicas, protocol=args.protocol, time=args.time)
    psf_path, pdb_path = inputs / "solvated.psf", inputs / "equilibrated.pdb"
    state = mm.XmlSerializer.deserialize((inputs / "state.xml").read_text())
    system = mm.XmlSerializer.deserialize((inputs / "system.xml").read_text())
    system.setDefaultPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    initial = SystemState(
        state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
        state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer),
    )
    universe = mda.Universe(str(psf_path), str(pdb_path))
    protein = universe.select_atoms("protein or nucleic")
    selected = protein.select_atoms(SELECTION)
    topology = app.CharmmPsfFile(str(psf_path))
    topology.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
    elements = [atom.element.symbol if atom.element else "" for atom in topology.topology.atoms()]
    if (len(protein) != 22 or len(selected) != 10 or
            sorted(elements[i] for i in selected.ix) != sorted("CCCCCCNNOO")):
        raise ValueError("Unexpected alanine atom selection or topology")
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton)
                       for i in range(system.getNumParticles())])
    if not np.allclose(masses[selected.ix], selected.masses, atol=1e-6, rtol=0):
        raise ValueError("Selected masses differ between the System and PSF")
    console = ConsoleConfig()
    exciter = ModeExciter(console)
    protocol, metadata = ensemble_metadata(inputs, args.replicas, args.seed, selected.ix, masses)
    vectors = load_ensemble(out, metadata)
    if vectors is None and args.protocol != "full":
        raise ValueError("Controlled studies require the sealed historical ensemble")
    if vectors is None and (out / "rep-struct-list").is_dir():
        hashes = inspect_legacy(out, args.replicas, ACTIVE, len(masses))
        # A published legacy checkpoint provides protocol provenance.
        for rep in out.glob("rep[0-9]*"):
            checkpoint = latest_checkpoint(rep)
            if checkpoint is not None:
                parameters = verify_checkpoint(checkpoint)["settings"]["parameters"]
                if (parameters.get("alanine_protocol") != protocol or parameters.get("seed") != args.seed
                        or parameters.get("modes") != ",".join(map(str, ACTIVE))
                        or parameters.get("model") != "HEAVY"):
                    raise ValueError(f"Legacy protocol differs in {checkpoint}")
        with np.load(out / "initial_enm.npz", allow_pickle=False) as initial_enm:
            if (not np.array_equal(initial_enm["positions_ang"], initial.positions_nm[selected.ix] * 10)
                    or not np.array_equal(initial_enm["system_indices"], selected.ix)
                    or not np.array_equal(initial_enm["masses_da"], masses[selected.ix])
                    or float(initial_enm["cutoff_ang"]) != CUTOFF_ANG):
                raise ValueError("Legacy ENM reference, mapping, masses or cutoff differ")
        if args.validate_combinations:
            print(json.dumps(hashes, indent=2))
            print("Legacy vectors inspected read-only; unused vectors have no historical hash.")
            return
        if not args.resume:
            require_new_ensemble(out)
    elif vectors is None:
        if args.resume or args.validate_combinations:
            raise ValueError("No saved ensemble in the output directory")
        require_new_ensemble(out)
        out.mkdir()
        mode_files = write_initial_ensemble(out, selected,
                                            initial.positions_nm[selected.ix] * 10, masses[selected.ix])
        publish_ensemble(out, exciter, universe, metadata, initial.positions_nm * 10,
                         [*mode_files, out / "initial_enm.npz", out / "contacts.csv"], "alanine")
    elif args.validate_combinations:
        print(f"Verified all {args.replicas} saved combinations.")
        return
    if args.prepare_only:
        return
    jobs = plan_replicas(out, args.run_replicas, args.time * 10, resume=args.resume)
    if not jobs:
        return

    def build(builder, psf_file, toppar_dir, temperature, str_box):
        return topology, system, "globular"

    enm_masses = masses[selected.ix]
    protein_indices = np.searchsorted(protein.ix, selected.ix)

    def write_spectrum(calc, positions_ang, base_name, nm_type, search_modes, input_dir, psffile, rtb=False):
        if nm_type != "heavy" or rtb:
            raise ValueError("Alanine requires the full heavy-atom ENM")
        coordinates = positions_ang[selected.ix]
        values, vectors, hessian, i, j, distances = tirion_spectrum(coordinates, enm_masses)
        columns = np.asarray(search_modes) - 1
        directory = Path(input_dir) / f"{base_name}_enm"
        directory.mkdir(exist_ok=True)
        path = directory / f"{base_name}_heavy_diversity_spectrum.npz"
        np.savez(path, schema=2, mode_numbering=MODE_NUMBERING, mode_numbers=search_modes,
                 column_indices=columns, modes=vectors[:, columns].T.reshape(-1, len(selected), 3),
                 stiffness=np.diag(values[columns]), atom_input_indices=protein_indices, enm_masses=enm_masses,
                 stiffness_units=STIFFNESS_UNITS, cutoff_ang=CUTOFF_ANG, spring_scale=SPRING_SCALE,
                 positions_ang=coordinates, contacts=np.column_stack((i, j)), distances_ang=distances,
                 hessian_reduced=hessian, eigenvalues=values, modes_mass_weighted=vectors)
        return str(path)

    class CudaEngine(runner.OpenMMSimulationEngine):
        def _select_platform(self, prefer, n_threads, device_index):
            platform = mm.Platform.getPlatformByName("CUDA")
            return platform, CUDA_PROPERTIES.copy()

        def __init__(self, *engine_args, **engine_kwargs):
            super().__init__(*engine_args, **engine_kwargs)
            context = self.simulation.context
            platform = context.getPlatform()
            effective = {name: platform.getPropertyValue(context, name) for name in CUDA_PROPERTIES}
            if effective != CUDA_PROPERTIES:
                raise RuntimeError(f"Unexpected CUDA context properties: {effective}")
            print(f"Effective CUDA context properties {effective}")

    class AlphaOnlyRunner(runner.SimulationRunner):
        def _enm_base_name(self):
            return "subspace_initial"

        def _compute_enm_modes(self, positions_ang, base_name, mode_numbers):
            return write_spectrum(None, positions_ang, base_name, "heavy", mode_numbers,
                                  os.getcwd(), self.psffile)

        def _read_enm_basis(self, base_name, mode_numbers, rep_dir, sel_ix=None):
            # Initial lookup in inputs deliberately falls through to a fresh
            # calculation, using the same writer as the subsequent recalculations.
            if Path(rep_dir).resolve() != Path.cwd():
                raise FileNotFoundError(base_name)
            return self._read_diversity_spectrum(base_name, mode_numbers, sel_ix)[0]

    options = SimpleNamespace(
        model="HEAVY", modes=",".join(map(str, ACTIVE)), selection=SELECTION, seed=args.seed,
        recalc=True, recalc_method="harmonized", subspace_alpha=0.5, subspace_beta=0.1,
        subspace_beta_count=3, subspace_search_modes=",".join(map(str, RESERVOIR)),
        no_correc=False, fixed=False, n_steps=50, nh_frequency=1.0, rtb=False,
        q_rotation_threshold=5.0, molecular_dcd=True, checkpoint_interval_cycles=100,
        alanine_protocol=protocol,
    )
    if args.protocol != "full":
        options.study_protocol = args.protocol
        options.subspace_beta = 0.0
    if args.protocol in ("rigid-q-only", CORRECTED_RIGID_PROTOCOL):
        options.recalc = False
        options.fixed = True
        options.rigid_q_only = True
    if args.protocol == CORRECTED_RIGID_PROTOCOL:
        options.excitation_convention = MASS_WEIGHTED_CONVENTION
    runner_type = AlphaOnlyRunner if args.protocol == "alpha-only" else runner.SimulationRunner
    previous = Path.cwd()
    try:
        os.chdir(out)
        with patch.object(runner.OpenMMSystemBuilder, "build", build), \
                patch.object(runner, "write_diversity_spectrum", write_spectrum), \
                patch.object(runner, "OpenMMSimulationEngine", CudaEngine):
            simulation = runner_type(
                console, options, str(out), str(inputs), str(psf_path), str(pdb_path),
                None, None, None, None, universe, len(masses), masses, enm_masses,
                args.energy, exciter, initial, platform="cuda",
            )
            simulation._temperature = 300.0
            print(f"Excitation energy {simulation.energy:.6f} kcal/mol "
                  f"(reinjection band {simulation.bottom:.6f} to {simulation.top:.6f} kcal/mol)",
                  flush=True)
            for rep, start_cycle in jobs:
                simulation.run_simulation(rep, start_cycle, args.time * 10)
                os.chdir(out)
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
