"""Prepare, verify or run the historical 24-vector alanine campaign on its T7."""
import argparse
from contextlib import chdir
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import MDAnalysis as mda
import numpy as np
import openmm as mm
from openmm import unit

if __package__:
    from . import alanine_cuda
else:
    import alanine_cuda
from pyadmd.io.checkpoints import file_digest, sync_directory, verify_checkpoint
from pyadmd.io.combinations import _coefficients, inspect_legacy, load_ensemble, read_vector


MOUNT = Path("/run/media/USER/T7")
UUID = "REPLACE-WITH-T7-UUID"
FILESYSTEM = "ext4"
CAMPAIGN = MOUNT / "pyAdMD/alanine-24rep-250ps-cuda"
CODE = Path(__file__).resolve().parent.parent
HISTORY = CODE / "alanine-rep13-elnemo-masses-cuda-20ps"
EQUILIBRATED = CODE.parent / "tests/alanine/alanine-rep13-beta01-20ps-v2/inputs"
PILOT_DIRECTORIES = {0.1875: "alanine-pilote-e01875-6rep-250ps-cuda",
                     0.25: "alanine-pilote-e02500-6rep-250ps-cuda"}
STUDY_DIRECTORIES = {
    "alpha-only": "alanine-controle-e01875-b-alpha-only-6rep-250ps-cuda",
    "rigid-q-only": "alanine-controle-e01875-c-rigid-q-only-6rep-250ps-cuda",
    alanine_cuda.CORRECTED_RIGID_PROTOCOL:
        "alanine-controle-e01875-c-rigid-q-only-mass-weighted-6rep-250ps-cuda",
}
INPUT_FILES = ("system.xml", "state.xml", "solvated.psf", "equilibrated.pdb")


def require_t7(target=None):
    target = CAMPAIGN if target is None else target
    result = subprocess.run(
        ["findmnt", "--mountpoint", str(MOUNT), "--json", "-o", "TARGET,UUID,FSTYPE,OPTIONS"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"T7 is not mounted at {MOUNT}")
    disks = json.loads(result.stdout)["filesystems"]
    if len(disks) != 1 or disks[0]["target"] != str(MOUNT) or disks[0]["uuid"] != UUID:
        raise RuntimeError(f"Unexpected disk at {MOUNT}; expected UUID {UUID}")
    if disks[0]["fstype"] != FILESYSTEM:
        raise RuntimeError(f"Unexpected filesystem at {MOUNT}; expected {FILESYSTEM}")
    if "rw" not in disks[0]["options"].split(",") or not os.access(MOUNT, os.W_OK):
        raise RuntimeError(f"T7 is not writable at {MOUNT}")
    if target.resolve() != target:
        raise RuntimeError("The campaign path must not redirect outside its designated directory")
    for existing in (target.parent, target, target / "inputs"):
        if existing.exists() and existing.stat().st_dev != MOUNT.stat().st_dev:
            raise RuntimeError(f"Path is on a different filesystem: {existing}")


def checksums(root):
    return {str(path.relative_to(root)): file_digest(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def state_and_masses(inputs):
    system = mm.XmlSerializer.deserialize((inputs / "system.xml").read_text())
    state = mm.XmlSerializer.deserialize((inputs / "state.xml").read_text())
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton)
                       for i in range(system.getNumParticles())])
    return system, state, masses


def prepare():
    require_t7()
    if CAMPAIGN.exists():
        raise FileExistsError(CAMPAIGN)
    historical_hashes = checksums(HISTORY)
    CAMPAIGN.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".alanine-import-", dir=CAMPAIGN.parent) as temporary:
        work = Path(temporary) / "campaign"
        shutil.copytree(HISTORY, work, copy_function=shutil.copyfile)
        if checksums(work) != historical_hashes:
            raise RuntimeError("Copied historical files differ from their source")
        inputs = work / "inputs"
        for name in INPUT_FILES:
            with (EQUILIBRATED / name).open("rb") as source, (inputs / name).open("xb") as dest:
                shutil.copyfileobj(source, dest)

        _, state, masses = state_and_masses(inputs)
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer) * 10
        with np.load(work / "initial_enm.npz", allow_pickle=False) as enm:
            indices = enm["system_indices"]
            np.testing.assert_array_equal(enm["positions_ang"], positions[indices])
            np.testing.assert_array_equal(enm["masses_da"], masses[indices])
            if float(enm["cutoff_ang"]) != alanine_cuda.CUTOFF_ANG:
                raise ValueError("Historical ENM cutoff differs from the alanine protocol")
            basis = enm["modes_mass_weighted"][:, np.array(alanine_cuda.ACTIVE) - 1]
        protocol, metadata = alanine_cuda.ensemble_metadata(inputs, 24, 42, indices, masses)
        for cycle in (100, 200):
            checkpoint = work / f"rep13/checkpoints/cycle-{cycle:012d}"
            saved = verify_checkpoint(checkpoint)
            parameters = saved["settings"]["parameters"]
            if (parameters["alanine_protocol"] != protocol or parameters["seed"] != 42
                    or saved["cycle"] != cycle or saved["step"] != cycle * 50):
                raise ValueError(f"Historical checkpoint has incompatible provenance: {checkpoint}")

        provenance = inspect_legacy(work, 24, alanine_cuda.ACTIVE, len(masses))
        directory = work / "rep-struct-list"
        vectors = np.stack([read_vector(directory / f"rep{i}_vector.vec", len(masses))[indices]
                            for i in range(1, 25)])
        flat = vectors.reshape(24, -1)
        np.testing.assert_allclose((flat @ basis) @ basis.T, flat, rtol=0, atol=1e-7)
        np.save(directory / "vectors.npy", vectors, allow_pickle=False)
        np.save(directory / "reference.npy", positions, allow_pickle=False)
        np.save(directory / "coefficients.npy",
                _coefficients(directory / "factors.csv", 24, alanine_cuda.ACTIVE), allow_pickle=False)
        dependencies = [*(path for path in inputs.rglob("*") if path.is_file()),
                        work / "initial_enm.npz", work / "contacts.csv"]
        manifest = {
            "schema": 1, "generation": metadata,
            "sha256": {path.name: file_digest(path) for path in directory.iterdir()},
            "dependencies": {str(path.relative_to(work)): file_digest(path) for path in dependencies},
            "import_provenance": provenance,
        }
        (work / "historical-sha256.json").write_text(json.dumps(historical_hashes, indent=2) + "\n")
        with (directory / "ensemble.json").open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        load_ensemble(work, metadata)
        if checksums(HISTORY) != historical_hashes or any(
                file_digest(work / name) != digest for name, digest in historical_hashes.items()):
            raise RuntimeError("Historical files changed during import")
        for path in work.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
        for path in sorted((p for p in work.rglob("*") if p.is_dir()),
                           key=lambda p: -len(p.parts)):
            sync_directory(path)
        sync_directory(work)
        require_t7()
        if CAMPAIGN.exists():
            raise FileExistsError(CAMPAIGN)
        work.rename(CAMPAIGN)
        sync_directory(CAMPAIGN.parent)
    print(f"Imported all 24 original vectors into {CAMPAIGN} without regeneration.")


def check():
    require_t7()
    if len(load_ensemble(CAMPAIGN)) != 24:
        raise ValueError("The prepared campaign must contain exactly 24 vectors")
    for name, digest in json.loads((CAMPAIGN / "historical-sha256.json").read_text()).items():
        if file_digest(CAMPAIGN / name) != digest:
            raise ValueError(f"Historical copy differs: {name}")
    system, state, _ = state_and_masses(CAMPAIGN / "inputs")
    system.setDefaultPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    platform = mm.Platform.getPlatformByName("CUDA")
    replica = CAMPAIGN / "rep13"
    with mda.coordinates.DCD.DCDReader(str(replica / "rep13.dcd")) as dcd:
        for cycle in (100, 200):
            checkpoint = replica / f"checkpoints/cycle-{cycle:012d}"
            saved = verify_checkpoint(checkpoint)
            integrator = mm.NoseHooverIntegrator(300 * unit.kelvin, 1 / unit.picosecond,
                                                2 * unit.femtosecond)
            context = mm.Context(system, integrator, platform, alanine_cuda.CUDA_PROPERTIES)
            context.loadCheckpoint((checkpoint / "checkpoint.chk").read_bytes())
            current = context.getState(positions=True, velocities=True, energy=True)
            if context.getStepCount() != saved["step"]:
                raise ValueError("CUDA checkpoint step differs from its manifest")
            time = current.getTime().value_in_unit(unit.picosecond)
            np.testing.assert_allclose(time, saved["time_ps"], rtol=0, atol=1e-9)
            positions = current.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            velocities = current.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            energies = [energy.value_in_unit(unit.kilojoule_per_mole) for energy in
                        (current.getPotentialEnergy(), current.getKineticEnergy())]
            if not all(np.isfinite(values).all() for values in (positions, velocities, energies)):
                raise ValueError("Nonfinite coordinates, velocities or energies in CUDA checkpoint")
            error = np.max(np.abs(positions - dcd[cycle - 1].positions))
            if error > 5e-5:
                raise ValueError("CUDA checkpoint position differs from the corresponding DCD frame")
            print(f"CUDA checkpoint on T7: cycle {cycle}, {time:.6f} ps, max DCD error {error:.3g} Å")
            del context, integrator
    print("All original files and the imported ensemble passed validation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("prepare")
    subcommands.add_parser("check")
    run = subcommands.add_parser("run")
    run.add_argument("--time", type=int, required=True)
    run.add_argument("--run-replicas", nargs="+", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--energy", type=float, default=alanine_cuda.DEFAULT_ENERGY,
                     choices=(alanine_cuda.DEFAULT_ENERGY, *PILOT_DIRECTORIES),
                     help="Excitation energy in kcal/mol; selects the dedicated T7 directory")
    run.add_argument("--protocol", choices=alanine_cuda.PROTOCOLS, default="full")
    args = parser.parse_args()
    require_t7()
    # Keeping this mount as a working directory also prevents a normal unmount
    # while preparation or a run is starting.
    with chdir(MOUNT):
        require_t7()
        if args.action == "prepare":
            prepare()
        elif args.action == "check":
            check()
        else:
            target = CAMPAIGN if args.energy == alanine_cuda.DEFAULT_ENERGY else (
                CAMPAIGN.parent / PILOT_DIRECTORIES[args.energy])
            if args.protocol != "full":
                if args.energy != alanine_cuda.STUDY_ENERGY:
                    parser.error("controlled protocols require --energy 0.1875")
                target = CAMPAIGN.parent / STUDY_DIRECTORIES[args.protocol]
            require_t7(target)
            if not (target / "rep-struct-list/ensemble.json").is_file():
                raise ValueError("The T7 campaign has not been prepared")
            sys.argv = ["alanine_cuda", "--inputs", str(target / "inputs"), "--out", str(target),
                        "--time", str(args.time), "--energy", str(args.energy),
                        "--protocol", args.protocol, "--run-replicas", *args.run_replicas]
            if args.resume:
                sys.argv.append("--resume")
            alanine_cuda.main()


if __name__ == "__main__":
    main()
