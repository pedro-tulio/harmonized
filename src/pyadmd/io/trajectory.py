"""Replica trajectory output from CPU coordinates, independently of the MD context."""

from contextlib import ExitStack
import os
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from openmm import app, unit
from MDAnalysis.lib.distances import minimize_vectors
from MDAnalysis.lib.mdamath import triclinic_box

from pyadmd.geometry import _kabsch_align
from pyadmd.io.checkpoints import file_digest, sync_directory


class MolecularOutput:
    """Topology-order bonded biopolymer, with a fixed per-replica fit target."""

    def __init__(self, source, seeds):
        adjacency = [[] for _ in source.atoms()]
        for a, b in source.bonds():
            adjacency[a.index].append(b.index)
            adjacency[b.index].append(a.index)
        seen = set()
        self.edges, self.roots = [], []
        for root in sorted(seeds):
            if root in seen:
                continue
            self.roots.append(root)
            queue = [root]
            seen.add(root)
            for parent in queue:
                for child in adjacency[parent]:
                    if child not in seen:
                        seen.add(child)
                        queue.append(child)
                        self.edges.append((parent, child))
        if not seen:
            raise ValueError("Molecular DCD requires a protein or nucleic acid selection")
        self.indices = np.array(sorted(seen))
        self.roots = np.asarray(self.roots)
        self.parents, self.children = np.asarray(self.edges, dtype=int).reshape(-1, 2).T
        del self.edges
        self.topology = app.Topology()
        self.heavy = []
        atoms, chains, residues = {}, {}, {}
        for atom in source.atoms():
            if atom.index not in seen:
                continue
            residue = atom.residue
            chain = residue.chain
            if chain not in chains:
                chains[chain] = self.topology.addChain(chain.id)
            if residue not in residues:
                residues[residue] = self.topology.addResidue(
                    residue.name, chains[chain], residue.id, residue.insertionCode,
                )
            copy = self.topology.addAtom(atom.name, atom.element, residues[residue])
            atoms[atom.index] = copy
            if atom.element is not None and atom.element.atomic_number > 1:
                self.heavy.append(copy.index)
        for a, b in source.bonds():
            if a.index in atoms and b.index in atoms:
                self.topology.addBond(atoms[a.index], atoms[b.index])

    def whole(self, positions, box):
        positions = np.asarray(positions)
        if box is None or not np.any(box):
            return positions[self.indices].copy()
        dimensions = triclinic_box(*np.asarray(box))
        if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
            raise ValueError("Degenerate periodic box for molecular trajectory")
        unwrapped = positions.copy()
        roots = self.roots
        origin = positions[roots[0]]
        unwrapped[roots] = origin + minimize_vectors(positions[roots] - origin, dimensions)
        if self.parents.size:
            deltas = minimize_vectors(positions[self.children] - positions[self.parents], dimensions)
            for parent, child, delta in zip(self.parents, self.children, deltas):
                unwrapped[child] = unwrapped[parent] + delta
        return unwrapped[self.indices]

    def initialize(self, positions, box):
        self.reference = self.whole(positions, box)
        self.aligned(positions, box)  # Reject an indeterminate fit before writing.
        pdb = Path("biomolecule_initial.pdb")
        reference = Path("biomolecule_initial.npy")
        if reference.exists():
            if not np.array_equal(self.reference, np.load(reference, allow_pickle=False)):
                raise ValueError("Existing molecular reference differs from the initial replica geometry")
        else:
            with reference.with_suffix(".pending").open("wb") as stream:
                np.save(stream, self.reference)
                stream.flush()
                os.fsync(stream.fileno())
            reference.with_suffix(".pending").rename(reference)
        if not pdb.exists():
            with pdb.with_suffix(".pending-pdb").open("w") as stream:
                app.PDBFile.writeFile(self.topology, self.reference * unit.nanometer, stream)
                stream.flush()
                os.fsync(stream.fileno())
            self._validate_pdb(pdb.with_suffix(".pending-pdb"))
            pdb.with_suffix(".pending-pdb").rename(pdb)
        else:
            self._validate_pdb(pdb)
        sync_directory(".")

    def _validate_pdb(self, path):
        """Read back the PDB with a reader independent of the OpenMM writer."""
        try:
            if path.stat().st_size == 0:
                raise ValueError("empty file")
            universe = mda.Universe(str(path), topology_format="PDB", format="PDB")
            names = [atom.name[:4] for atom in self.topology.atoms()]
            if (universe.atoms.names.tolist() != names
                    or not np.allclose(universe.atoms.positions, self.reference * 10.,
                                       atol=5.1e-4, rtol=6e-8)):
                raise ValueError("atom order or coordinates differ from the DCD reference")
        except (OSError, ValueError, TypeError, IndexError, EOFError) as exc:
            raise ValueError(f"Invalid initial biomolecule PDB {path}: {exc}") from exc

    def metadata(self):
        return {"indices": self.indices.tolist(), "heavy": self.heavy,
                "pdb_sha256": file_digest("biomolecule_initial.pdb"),
                "reference_sha256": file_digest("biomolecule_initial.npy")}

    def restore(self, metadata):
        if (metadata is None or not Path("biomolecule_initial.pdb").is_file()
                or not Path("biomolecule_initial.npy").is_file() or self.metadata() != metadata):
            raise ValueError("Molecular trajectory initial reference is missing or has changed")
        self.reference = np.load("biomolecule_initial.npy", allow_pickle=False)
        self._validate_pdb(Path("biomolecule_initial.pdb"))

    def aligned(self, positions, box):
        whole = self.whole(positions, box)
        heavy = whole[self.heavy]
        target = self.reference[self.heavy]
        _, rotation = _kabsch_align(heavy, target, np.ones(len(heavy)))
        return (whole - heavy.mean(axis=0)) @ rotation + target.mean(axis=0)


class ReplicaTrajectories:
    """Record one segment per invocation and seal its valid prefix at checkpoints."""

    def __init__(self, rep, steps, topology, full_interval, molecular_interval,
                 molecule=None, previous=()):
        self.rep, self.steps = rep, steps
        self.full_interval, self.molecular_interval = full_interval, molecular_interval
        self.topology, self.molecule = topology, molecule
        self.previous = list(previous)
        self.writers = {}
        self.files = ExitStack()

    def close(self):
        self.files.close()

    def write(self, cycle, positions, box):
        if self.full_interval and cycle % self.full_interval == 0:
            self._write("full", cycle, self.full_interval, self.topology, positions, box)
        if self.molecular_interval and cycle % self.molecular_interval == 0:
            self._write("molecular", cycle, self.molecular_interval, self.molecule.topology,
                        self.molecule.aligned(positions, box), None)

    def _write(self, kind, cycle, interval, topology, positions, box):
        if kind not in self.writers:
            stem = f"rep{self.rep}" + ("_molecule" if kind == "molecular" else "")
            path = Path(f"{stem}.dcd")
            index = 1
            while True:
                try:
                    stream = self.files.enter_context(path.open("xb"))
                    break
                except FileExistsError:
                    path = Path(f"{stem}.segment-{index:04d}.dcd")
                    index += 1
            dcd = app.DCDFile(stream, topology, 0.002,
                              firstStep=cycle * self.steps, interval=interval * self.steps)
            self.writers[kind] = (stream, dcd, {
                "kind": kind, "file": path.name, "first_cycle": cycle,
                "interval_cycles": interval, "frames": 0,
            })
        stream, dcd, segment = self.writers[kind]
        dcd.writeModel(positions, periodicBoxVectors=box)
        segment["frames"] += 1

    def manifest(self):
        for stream, _, _ in self.writers.values():
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(".")
        return self.previous + [segment.copy() for _, _, segment in self.writers.values()]


def write_vmd_loaders(segments, psf_path):
    """Publish ready-to-source VMD loaders with the same valid ranges as the bundle."""

    def tcl_word(value):
        escaped = str(value).translate(str.maketrans({
            "\\": "\\\\", '"': '\\"', "$": "\\$", "[": "\\[", "]": "\\]",
            "\n": "\\n", "\r": "\\r",
        }))
        return f'"{escaped}"'

    for kind, topology, file_type in (
        ("full", psf_path, "psf"),
        ("molecular", "biomolecule_initial.pdb", "pdb"),
    ):
        selected = [segment for segment in segments if segment["kind"] == kind]
        if not selected:
            continue
        with open(f"load-{kind}.vmd.tcl", "w") as script:
            script.write("# In VMD: source this file to load the committed replica trajectory.\n")
            script.write(
                "set pyadmd_repdir [file normalize [file join [file dirname [info script]] ../..]]\n"
            )
            script.write(
                f"set pyadmd_molid [mol new [file join $pyadmd_repdir {tcl_word(topology)}] "
                f"type {file_type} waitfor all]\n"
            )
            if kind == "molecular":
                # A PDB contributes one extra coordinate frame when opened as topology.
                script.write("animate delete beg 0 end 0 skip 0 $pyadmd_molid\n")
            for segment in selected:
                script.write(
                    f"mol addfile [file join $pyadmd_repdir {tcl_word(segment['file'])}] "
                    f"type dcd first 0 last {segment['frames'] - 1} step 1 waitfor all "
                    "molid $pyadmd_molid\n"
                )
