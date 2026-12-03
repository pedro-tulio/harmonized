"""Persist the original ensemble and validate replica identity before execution."""

import csv
import json
import os
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

import numpy as np

from pyadmd.io.checkpoints import file_digest, latest_checkpoint, sync_directory, verify_checkpoint


def add_combination_options(parser, *, validation=True):
    parser.add_argument("-rep", "--replicas", type=int, metavar="N",
                        help="Total number of initial combinations")
    parser.add_argument("--num-combinations", type=int, metavar="N",
                        help="Explicit equivalent of --replicas")
    parser.add_argument("--run-replicas", nargs="+", default=["all"], metavar="ID",
                        help="Replicas to execute: all or a list such as 1 5-7 12 15")
    if validation:
        parser.add_argument("--validate-combinations", action="store_true",
                            help="Validate the saved ensemble or inspect legacy vectors without writing")


def resolve_combination_options(parser, args, default, root):
    counts = [v for v in (args.replicas, args.num_combinations) if v is not None]
    if counts and (counts[0] <= 0 or len(set(counts)) != 1):
        parser.error("--replicas and --num-combinations must agree and be positive")
    try:
        vectors = load_ensemble(root)
        if vectors is not None:
            count = len(vectors)
            if counts and counts[0] != count:
                raise ValueError(count_mismatch(count, counts[0]))
        elif not counts and (root / "rep-struct-list").is_dir():
            count = len(list((root / "rep-struct-list").glob("rep*_vector.vec")))
            if not count:
                raise ValueError("Existing combination directory contains no saved vectors")
        else:
            count = counts[0] if counts else default
        args.replicas = count
        args.run_replicas = replica_numbers(args.run_replicas, count)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    del args.num_combinations


def count_mismatch(saved, requested):
    return (f"This series has {saved} combinations, not {requested}. "
            f"Keep --num-combinations {saved}; use --run-replicas {requested} "
            "to select that replica.")


def replica_numbers(tokens, count):
    if tokens == ["all"]:
        return list(range(1, count + 1))
    chosen = set()
    for token in tokens:
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", token):
            raise ValueError(f"Invalid replica selection {token!r}; use all or indices/ranges")
        limits = list(map(int, token.split("-")))
        first, last = limits[0], limits[-1]
        if not 1 <= first <= last <= count:
            raise ValueError(f"Replica selection {token!r} must be within 1–{count}")
        chosen.update(range(first, last + 1))
    return sorted(chosen)


def read_vector(path, atom_count):
    """Read the exact double-precision payload of an existing NAMDBIN file."""
    data = path.read_bytes()
    if len(data) != 4 + 24 * atom_count:
        raise ValueError(f"Invalid atom count or file length in {path}")
    if struct.unpack("<i", data[:4])[0] == atom_count:
        endian = "<"
    elif struct.unpack(">i", data[:4])[0] == atom_count:
        endian = ">"
    else:
        raise ValueError(f"Invalid NAMDBIN atom count in {path}")
    values = np.frombuffer(data, dtype=endian + "f8", offset=4).reshape(atom_count, 3)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite initial vector in {path}")
    return values


def _coefficients(path, count, modes):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows or rows[0] != ["Combination", *(f"Mode {n}" for n in modes)]:
        raise ValueError(f"Unexpected coefficient labels in {path}")
    if [int(row[0]) for row in rows[1:]] != list(range(1, count + 1)):
        raise ValueError(f"Unexpected coefficient order in {path}")
    values = np.asarray([row[1:] for row in rows[1:]], dtype=float)
    if values.shape != (count, len(modes)) or not np.isfinite(values).all():
        raise ValueError(f"Invalid coefficients in {path}")
    return values


def _vector_paths(directory, count):
    paths = [directory / f"rep{rep}_vector.vec" for rep in range(1, count + 1)]
    if set(paths) != set(directory.glob("rep*_vector.vec")):
        actual = len(list(directory.glob("rep*_vector.vec")))
        raise ValueError(f"Found {actual} saved combinations, requested {count}. "
                         "Keep the original --num-combinations and use --run-replicas to select a replica "
                         "(for example --num-combinations 24 --run-replicas 13).")
    return paths


def _check_replica_copies(root, hashes):
    matched = {}
    for copy in root.glob("rep*/pff_vector.vec"):
        if re.fullmatch(r"rep[0-9]+", copy.parent.name):
            name = f"{copy.parent.name}_vector.vec"
            if name not in hashes or file_digest(copy) != hashes[name]:
                raise ValueError(f"Saved initial vector differs from replica provenance: {copy}")
            matched[name] = hashes[name]
    return matched


def inspect_legacy(root, count, modes, atom_count=None):
    """Inspect legacy originals without claiming a historical digest for unused vectors."""
    directory = root / "rep-struct-list"
    paths = _vector_paths(directory, count)
    _coefficients(directory / "factors.csv", count, modes)
    hashes = {}
    atom_count = atom_count if atom_count is not None else (paths[0].stat().st_size - 4) // 24
    for path in paths:
        read_vector(path, atom_count)
        hashes[path.name] = file_digest(path)
    matched = _check_replica_copies(root, hashes)
    return {"archived_identity_verified": matched,
            "current_integrity_only": {name: digest for name, digest in hashes.items() if name not in matched}}


def load_ensemble(root, expected=None):
    directory = root / "rep-struct-list"
    path = directory / "ensemble.json"
    if not path.is_file():
        if (directory / "vectors.npy").exists():
            raise ValueError(f"Missing ensemble manifest: {path}")
        return None
    return _validate_ensemble(root, directory, json.loads(path.read_text()), expected)


def _validate_ensemble(root, directory, manifest, expected):
    if manifest["schema"] != 1:
        raise ValueError("Unsupported initial ensemble schema")
    metadata = manifest["generation"]
    count = metadata["count"]
    if type(count) is not int or count <= 0:
        raise ValueError("Invalid combination count in ensemble manifest")
    if expected is not None and count != expected["count"]:
        raise ValueError(count_mismatch(count, expected["count"]))
    if expected is not None:
        different = [key for key, value in expected.items() if metadata.get(key) != value]
        if different:
            raise ValueError("Incompatible initial ensemble: " + ", ".join(different))
    paths = _vector_paths(directory, count)
    hashes = manifest["sha256"]
    required = {path.name for path in paths} | {"vectors.npy", "coefficients.npy", "reference.npy", "factors.csv"}
    if set(hashes) != required:
        raise ValueError("Incomplete ensemble manifest")
    for name, digest in hashes.items():
        if file_digest(directory / name) != digest:
            raise ValueError(f"Initial ensemble SHA-256 mismatch: {name}")
    for name, digest in manifest["dependencies"].items():
        dependency = root / name
        if root.resolve() not in dependency.resolve().parents or file_digest(dependency) != digest:
            raise ValueError(f"Initial ensemble dependency SHA-256 mismatch: {name}")
    _check_replica_copies(root, hashes)
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    indices = np.asarray(metadata["atom_indices"])
    atom_count = metadata["atom_count"]
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices)
            or np.any((indices < 0) | (indices >= atom_count))
            or vectors.shape != (count, len(indices), 3) or not np.isfinite(vectors).all()):
        raise ValueError("Invalid saved ensemble array or atom mapping")
    if not np.array_equal(np.load(directory / "coefficients.npy", allow_pickle=False),
                          _coefficients(directory / "factors.csv", count, metadata["modes"])):
        raise ValueError("Saved coefficients differ from the original generator CSV")
    reference = np.load(directory / "reference.npy", allow_pickle=False)
    if reference.shape != (atom_count, 3) or not np.isfinite(reference).all():
        raise ValueError("Invalid saved ENM reference coordinates")
    outside = np.setdiff1d(np.arange(atom_count), indices)
    for path, vector in zip(paths, vectors, strict=True):
        # The legacy MDAnalysis NAMDBIN writer goes through float32 positions.
        payload = read_vector(path, atom_count)
        if np.any(payload[outside] != 0) or not np.array_equal(
                payload[indices], vector.astype(np.float32)):
            raise ValueError(f"Saved NAMDBIN vector differs from its ensemble row: {path}")
    return vectors


def validate_replica_vector(root, replica):
    """Recheck the replica's actual input immediately before entering its runner."""
    directory = root / "rep-struct-list"
    manifest = directory / "ensemble.json"
    if manifest.is_file():
        name = f"rep{replica}_vector.vec"
        expected = json.loads(manifest.read_text())["sha256"].get(name)
        if expected is None or file_digest(directory / name) != expected:
            raise ValueError(f"Initial ensemble SHA-256 mismatch: {name}")
        archived = root / f"rep{replica}" / "pff_vector.vec"
        if archived.exists() and file_digest(archived) != expected:
            raise ValueError(f"Saved initial vector differs from replica provenance: {archived}")
    elif (directory / "vectors.npy").exists():
        raise ValueError(f"Missing ensemble manifest: {manifest}")


def require_new_ensemble(root):
    if (root / "rep-struct-list").exists() or any(
            re.fullmatch(r"rep[0-9]+", path.name) for path in root.glob("rep*")):
        raise ValueError("Existing ensemble or replicas without a validated manifest; "
                         "use --validate-combinations for a read-only legacy check. "
                         "Existing vectors will not be regenerated.")


def publish_ensemble(root, exciter, universe, metadata, reference, dependencies, base_name):
    """Run the unchanged generator in isolation and publish its entire output together."""
    require_new_ensemble(root)
    count, modes = metadata["count"], metadata["modes"]
    with TemporaryDirectory(prefix=".ensemble-", dir=root) as temp:
        staging = Path(temp)
        # The generator reads inputs below its cwd and writes factors.csv there.
        (staging / "inputs").symlink_to((root / "inputs").resolve(), target_is_directory=True)
        vectors = exciter.generate_factors(count, len(modes), str(staging), modes,
                                           metadata["model"], base_name, universe, seed=metadata["seed"])
        exciter.combine_modes(count, vectors, str(staging), universe,
                              atom_indices=np.asarray(metadata["atom_indices"]))
        directory = staging / "rep-struct-list"
        np.save(directory / "vectors.npy", vectors, allow_pickle=False)
        np.save(directory / "reference.npy", reference, allow_pickle=False)
        np.save(directory / "coefficients.npy",
                _coefficients(directory / "factors.csv", count, modes), allow_pickle=False)
        hashes = {path.name: file_digest(path) for path in directory.iterdir()}
        # Durably finish the files referenced by the manifest before publication.
        dependency_hashes = {}
        parents = set()
        for path in dependencies:
            path = Path(path)
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            dependency_hashes[str(path.relative_to(root))] = file_digest(path)
            parents.update(parent for parent in path.parents if root in parent.parents)
        for parent in sorted(parents, key=lambda path: -len(path.parts)):
            sync_directory(parent)
        manifest = {"schema": 1, "generation": metadata, "sha256": hashes,
                    "dependencies": dependency_hashes}
        # Validate content in staging, before creating even the staged manifest.
        verified = _validate_ensemble(root, directory, manifest, metadata)
        for path in directory.iterdir():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        with (directory / "ensemble.json").open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(directory)
        sync_directory(staging)
        require_new_ensemble(root)
        directory.rename(root / "rep-struct-list")
        sync_directory(root)
    return verified


def plan_replicas(root, replicas, end, *, resume=False):
    """Select fresh replicas or checked continuations without overwriting existing work."""
    jobs = []
    for rep in replicas:
        directory = root / f"rep{rep}"
        if not directory.exists():
            if not resume:
                jobs.append((rep, 0))
            continue
        bundle = latest_checkpoint(directory)
        if bundle is None:
            if resume:
                raise ValueError(f"Replica {rep} has no published checkpoint; preserve its existing files")
            print(f"Replica {rep} already has files; preserving it.")
            continue
        cycle = verify_checkpoint(bundle)["cycle"]
        if cycle >= end:
            print(f"Replica {rep} already reached cycle {cycle}.")
        elif resume:
            jobs.append((rep, cycle))
        else:
            print(f"Replica {rep} is interrupted at cycle {cycle}; use the restart command to continue it.")
    return jobs
