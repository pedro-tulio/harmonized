"""Per-subcommand implementations."""

import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from openmm import app, unit

from pyadmd.console import ConsoleConfig
from pyadmd.io.checkpoints import file_digest, latest_checkpoint, verify_checkpoint
from pyadmd.io.combinations import (inspect_legacy, load_ensemble, plan_replicas,
                                    publish_ensemble, require_new_ensemble)
from pyadmd.io.dcd import find_last_completed_cycle
from pyadmd.io.namd import NAMDInputReader
from pyadmd.io.openmm_restart import OpenMMRestartReader
from pyadmd.io.params import ParameterStorage
from pyadmd.io.state import (
    SystemState,
    load_reference_state,
    make_reference_universe,
    save_reference_state,
)
from pyadmd.enm.calculator import ENMCalculator
from pyadmd.enm.analysis import ENMAnalyzer
from pyadmd.enm.spectrum import MODE_NUMBERING, excitation_mask
from pyadmd.modes.exciter import ModeExciter
from pyadmd.simulation.runner import SimulationRunner
from pyadmd.fel.calculator import FreeEnergyCalculator, export_cluster
from pyadmd.utils import ensure_charmm_toppar, unzip_file, write_charmm_nm


def cmd_run(args: Any, console: ConsoleConfig, cwd: str, input_dir: str,
            enm_calculator: ENMCalculator, mode_exciter: ModeExciter,
            param_storage: ParameterStorage) -> None:
    """
    Implements ``pyadmd run``: set up inputs, compute/load normal modes,
    generate mode combinations, and run all replicas.

    Args:
        args: Parsed CLI arguments for the ``run`` subcommand.
        console: Console configuration for formatted output.
        cwd: Current working directory.
        input_dir: ``{cwd}/inputs`` directory path.
        enm_calculator: Shared ENMCalculator instance.
        mode_exciter: Shared ModeExciter instance.
        param_storage: Shared ParameterStorage instance.
    """
    print(f"{console.PGM_NAM}{console.TLE}Setup and run aMDeNM simulations{console.STD}\n")


    psffile = args.psffile
    pdbfile = args.pdbfile
    modefile = None
    if args.modefile:
        modefile = args.modefile

    common_files = [psffile, pdbfile]
    if args.modefile:
        common_files.append(modefile)

    itype = args.source   # 'NAMD' or 'OPENMM'

    if itype == 'NAMD':
        coorfile = args.coorfile
        velfile  = args.velfile
        xscfile  = args.xscfile
        strfile  = args.strfile
        engine_files = [coorfile, velfile, xscfile, strfile]
        rstfile  = None
    else:   # OPENMM
        rstfile  = args.rstfile
        coorfile = velfile = xscfile = None
        strfile  = args.strfile   # optional
        engine_files = [rstfile]
        if strfile:
            engine_files.append(strfile)

    root = Path(cwd)
    originals = [Path(file) for file in common_files + engine_files]
    for file in originals:
        if not file.is_file():
            raise FileNotFoundError(file)
    input_hashes = {file.name: file_digest(file) for file in originals}
    if len(input_hashes) != len(originals):
        raise ValueError("Input files must have distinct names when archived")
    modes_requested = [int(s) for s in args.modes.split(",")]
    generation = {
        "count": args.replicas, "seed": args.seed, "modes": modes_requested,
        "model": args.model.lower(), "cutoff": args.cutoff, "rtb": args.rtb,
        "effective_cutoff_ang": (args.cutoff if args.cutoff is not None else
                                 {"CA": 15.0, "HEAVY": 12.0}.get(args.model)),
        "input_sha256": input_hashes,
        "search_modes": args.subspace_search_modes,
    }
    factors = load_ensemble(root, generation)
    if args.validate_combinations:
        if factors is None:
            previous = param_storage.load_parameters()
            if previous is not None:
                saved = previous["args"]
                if (saved.replicas, saved.seed, previous["nm_parsed"], saved.model, getattr(saved, "cutoff", None)) != (
                        args.replicas, args.seed, modes_requested, args.model, args.cutoff):
                    raise ValueError("Requested N, seed, modes, model or cutoff differ from legacy parameters")
            for name, digest in input_hashes.items():
                archived = Path(input_dir) / name
                if archived.is_file() and file_digest(archived) != digest:
                    raise ValueError(f"Legacy input differs from archived copy: {name}")
            atom_count = app.CharmmPsfFile(psffile).topology.getNumAtoms()
            hashes = inspect_legacy(root, args.replicas, modes_requested, atom_count)
            print(json.dumps(hashes, indent=2))
            print("Legacy vectors inspected read-only; unused vectors have no historical hash.")
        else:
            print(f"Verified all {args.replicas} saved combinations.")
        return
    if factors is None:
        # Never prepare again in a directory that already contains a series.
        if (root / "rep-struct-list").is_dir():
            inspect_legacy(root, args.replicas, modes_requested)
        require_new_ensemble(root)
        for file in originals:
            archived = Path(input_dir) / file.name
            if archived.exists() and file_digest(archived) != input_hashes[file.name]:
                raise ValueError(f"Existing archived input differs: {archived}")
        ensure_charmm_toppar(input_dir)
        for file in originals:
            if not (Path(input_dir) / file.name).is_file():
                shutil.copy(file, input_dir)

    psffile = f"{input_dir}/{psffile.split('/')[-1]}"
    pdbfile = f"{input_dir}/{pdbfile.split('/')[-1]}"
    if args.modefile:
        modefile = f"{input_dir}/{modefile.split('/')[-1]}"

    if itype == 'NAMD':
        coorfile = f"{input_dir}/{coorfile.split('/')[-1]}"
        velfile  = f"{input_dir}/{velfile.split('/')[-1]}"
        xscfile  = f"{input_dir}/{xscfile.split('/')[-1]}"
        strfile  = f"{input_dir}/{strfile.split('/')[-1]}"
    else:
        rstfile = f"{input_dir}/{rstfile.split('/')[-1]}"
        if strfile:
            strfile = f"{input_dir}/{strfile.split('/')[-1]}"

    if itype == 'NAMD':
        print(f"{console.PGM_NAM}Reading initial NAMD inputs (one-time conversion)...")
        init_state = NAMDInputReader.read_system(psffile, coorfile, velfile, xscfile)
        a, b, c = init_state.box_vectors_nm
        R = NAMDInputReader.align_box_to_x(a, b, c)
        init_state.positions_nm     = (R @ init_state.positions_nm.T).T
        init_state.velocities_nm_ps = (R @ init_state.velocities_nm_ps.T).T
        a_rot = R @ a;  a_rot[1] = 0.0;  a_rot[2] = 0.0
        b_rot = R @ b;  b_rot[2] = 0.0
        c_rot = R @ c
        init_state.box_vectors_nm = [a_rot, b_rot, c_rot]
    else:
        print(f"{console.PGM_NAM}Reading OpenMM restart file: "
              f"{console.EXT}{rstfile.split('/')[-1]}{console.STD}...")
        init_state = OpenMMRestartReader.read_state(rstfile)

    init_pos_ang = init_state.positions_nm * 10.0   # nm → Å

    sys_coor = make_reference_universe(psffile, init_pos_ang)
    sys_mass = sys_coor.atoms.masses
    n_atoms  = sys_coor.atoms.n_atoms
    sel_mass = sys_coor.atoms.select_atoms(args.selection).masses

    nm_type  = args.model.lower()
    modes    = args.modes
    nm_parsed = [int(s) for s in modes.split(',')]
    energy   = args.energy
    sim_time = args.time
    use_rtb  = getattr(args, 'rtb', False)

    if itype == 'NAMD':
        base_name = os.path.splitext(os.path.basename(coorfile))[0]
    else:
        base_name = os.path.splitext(os.path.basename(rstfile))[0]

    if args.no_correc:
        n_steps = 1000  # Standard MDeNM: 1000 MD steps per cycle (2 fs/step → 2.0 ps/cycle)
    else:
        n_steps = args.cycle_steps  # Adaptive/constant MDeNM (--cycle-steps, default 50 → 0.1 ps/cycle)
    args.n_steps = n_steps
    end_loop = int(sim_time / (n_steps * 0.002))

    enm_labels = nm_parsed
    if (getattr(args, "recalc_method", "random") == "harmonized"
            and getattr(args, "subspace_search_modes", None)):
        enm_labels = [int(label) for label in args.subspace_search_modes.split(',') if label.strip()]

    if args.model != "CHARMM":
        args.mode_numbering = MODE_NUMBERING
    jobs = plan_replicas(root, args.run_replicas, end_loop)
    ignored = {"run_replicas", "validate_combinations"}
    run_parameters = {k: v for k, v in vars(args).items() if k not in ignored}
    if factors is None:
        save_reference_state(input_dir, init_pos_ang, init_state.box_vectors_nm,
                             init_state.velocities_nm_ps)
        if nm_type == "charmm":
            write_charmm_nm(modes, psffile, modefile, cwd)
        else:
            enm_calculator.compute_enm(init_pos_ang, base_name, nm_type, enm_labels,
                                       input_dir, psffile, cutoff=args.cutoff, rtb=use_rtb)
        unzip_file(f"{input_dir}/charmm_toppar.zip", input_dir)
        mode_selection = "segid PRO*" if nm_type == "charmm" else "protein or nucleic"
        mode_indices = sys_coor.select_atoms(mode_selection).ix
        mode_paths = [(Path(input_dir) / f"mode_nm{label}.crd" if nm_type == "charmm" else
                       Path(input_dir) / f"{base_name}_enm/{base_name}_{nm_type}_mode_{label}.xyz")
                      for label in enm_labels]
        generation.update(atom_indices=mode_indices.tolist(), atom_count=n_atoms, masses_da=sys_mass.tolist(),
                          source=itype, numbering=getattr(args, "mode_numbering", None),
                          initial_run_parameters=run_parameters)
        dependencies = [Path(input_dir) / name for name in input_hashes]
        dependencies += mode_paths + sorted(Path(input_dir).glob("init_reference_*.npy"))
        factors = publish_ensemble(root, mode_exciter, sys_coor, generation, init_pos_ang,
                                   dependencies, base_name)
        param_storage.save_parameters(args, factors, nm_parsed, end_loop, cwd)
    else:
        previous = param_storage.load_parameters()
        if previous is None:
            if any(path.is_dir() and path.name[3:].isdigit() for path in root.glob("rep*")):
                raise ValueError("Missing run parameters for an existing replica")
            # Recover an interruption between publishing the ensemble and writing params.
            load_ensemble(root, {**generation, "initial_run_parameters": run_parameters})
        elif {k: v for k, v in vars(previous["args"]).items() if k not in ignored} != run_parameters:
            raise ValueError("Run parameters differ from the saved series; use restart or append for continuations")
        mode_selection = "segid PRO*" if nm_type == "charmm" else "protein or nucleic"
        load_ensemble(root, {**generation, "atom_indices": sys_coor.select_atoms(mode_selection).ix.tolist(),
                             "atom_count": n_atoms, "masses_da": sys_mass.tolist(), "source": itype})
        if previous is None:
            param_storage.save_parameters(args, factors, nm_parsed, end_loop, cwd)
    if not jobs:
        return

    sim_runner = SimulationRunner(
        console, args, cwd, input_dir, psffile, pdbfile, coorfile, velfile,
        xscfile, strfile, sys_coor, n_atoms, sys_mass, sel_mass, energy,
        mode_exciter, init_state=init_state,
    )
    for rep, start in jobs:
        sim_runner.run_simulation(rep, start, end_loop)
        os.chdir(cwd)


def cmd_restart(console: ConsoleConfig, mode_exciter: ModeExciter,
                param_storage: ParameterStorage) -> None:
    """
    Implements ``pyadmd restart``: resume any replicas that have not yet
    reached their target cycle count.

    Args:
        console: Console configuration for formatted output.
        mode_exciter: Shared ModeExciter instance.
        param_storage: Shared ParameterStorage instance.
    """
    print(f"{console.PGM_NAM}{console.TLE}Restart unfinished pyAdMD simulation{console.STD}\n")

    params = param_storage.load_parameters()
    if params is None:
        sys.exit(1)

    args      = params['args']
    if (args.model.upper() in ('CA', 'HEAVY')
            and getattr(args, 'mode_numbering', None) != MODE_NUMBERING):
        raise ValueError("Saved ENM run has no verified physical mode numbering; start a fresh run")
    end_loop  = params['end_loop']
    cwd       = params['cwd']

    managed_ensemble = load_ensemble(Path(cwd), {
        "count": args.replicas, "modes": params["nm_parsed"], "seed": args.seed,
        "model": args.model.lower(), "cutoff": getattr(args, "cutoff", None),
    }) is not None

    input_dir = f"{cwd}/inputs"
    itype     = getattr(args, 'source', 'NAMD').upper()

    psffile = f"{input_dir}/{args.psffile.split('/')[-1]}"
    pdbfile = f"{input_dir}/{args.pdbfile.split('/')[-1]}"

    if itype == 'NAMD':
        coorfile = f"{input_dir}/{args.coorfile.split('/')[-1]}"
        velfile  = f"{input_dir}/{args.velfile.split('/')[-1]}"
        xscfile  = f"{input_dir}/{args.xscfile.split('/')[-1]}"
        strfile  = (f"{input_dir}/{args.strfile.split('/')[-1]}"
                    if getattr(args, 'strfile', None) else None)
        rstfile  = None
    else:
        rstfile  = f"{input_dir}/{args.rstfile.split('/')[-1]}"
        coorfile = velfile = xscfile = None
        strfile  = (f"{input_dir}/{args.strfile.split('/')[-1]}"
                    if getattr(args, 'strfile', None) else None)

    energy    = args.energy
    selection = args.selection
    replicas  = args.replicas

    try:
        ref_positions_ang, ref_box_nm, ref_vel_nm_ps = load_reference_state(input_dir)
        init_state = SystemState(
            positions_nm     = ref_positions_ang * 0.1,
            velocities_nm_ps = ref_vel_nm_ps,
            box_vectors_nm   = ref_box_nm,
        )
        print(f"{console.PGM_NAM}Reference state loaded from saved .npy files.")
    except FileNotFoundError:
        if itype == 'NAMD':
            print(f"{console.PGM_WRN}Reference state not found; "
                  "reading NAMD binary inputs.")
            init_state = NAMDInputReader.read_system(
                psffile, coorfile, velfile, xscfile)
            a, b, c = init_state.box_vectors_nm
            R = NAMDInputReader.align_box_to_x(a, b, c)
            init_state.positions_nm     = (R @ init_state.positions_nm.T).T
            init_state.velocities_nm_ps = (R @ init_state.velocities_nm_ps.T).T
            a_rot = R @ a;  a_rot[1] = 0.0;  a_rot[2] = 0.0
            b_rot = R @ b;  b_rot[2] = 0.0
            c_rot = R @ c
            init_state.box_vectors_nm = [a_rot, b_rot, c_rot]
        else:
            print(f"{console.PGM_WRN}Reference state not found; "
                  "reading OpenMM restart file.")
            init_state = OpenMMRestartReader.read_state(rstfile)

    if init_state.velocities_nm_ps is None:
        print(f"{console.PGM_WRN}Reference state has no velocities; "
              "reading original input files to recover them.")
        if itype == 'NAMD':
            _vel_state = NAMDInputReader.read_system(
                psffile, coorfile, velfile, xscfile)
            a, b, c = _vel_state.box_vectors_nm
            R = NAMDInputReader.align_box_to_x(a, b, c)
            init_state.velocities_nm_ps = (R @ _vel_state.velocities_nm_ps.T).T
        else:
            _vel_state = OpenMMRestartReader.read_state(rstfile)
            init_state.velocities_nm_ps = _vel_state.velocities_nm_ps
        del _vel_state

    init_pos_ang = init_state.positions_nm * 10.0
    sys_coor = make_reference_universe(psffile, init_pos_ang)
    sys_mass = sys_coor.atoms.masses
    n_atoms  = sys_coor.atoms.n_atoms
    sel_mass = sys_coor.atoms.select_atoms(selection).masses

    sim_runner = SimulationRunner(
        console, args, cwd, input_dir, psffile, pdbfile, coorfile, velfile,
        xscfile, strfile, sys_coor, n_atoms, sys_mass, sel_mass, energy,
        mode_exciter, init_state=init_state,
    )

    if managed_ensemble:
        root = Path(cwd)
        replicas_to_process = [rep for rep, _ in plan_replicas(
            root, range(1, replicas + 1), end_loop, resume=True)]
        # Retain the historical ability to finish an all-replica launch,
        # while respecting a subset explicitly requested for the first launch.
        replicas_to_process.extend(rep for rep in args.run_replicas
                                   if not (root / f"rep{rep}").exists())
    else:
        replicas_to_process = []
        for rep in range(1, replicas + 1):
            rep_dir = Path(cwd) / f"rep{rep}"
            if not rep_dir.exists():
                replicas_to_process.append(rep)
            elif 0 < find_last_completed_cycle(rep_dir) < end_loop:
                replicas_to_process.append(rep)

    if not replicas_to_process:
        print(f"\n{console.PGM_WRN}All replicas are already completed. No need to restart.")
        return

    for rep in replicas_to_process:
        rep_dir    = f"{cwd}/rep{rep}"
        last_cycle = find_last_completed_cycle(rep_dir)

        if os.path.exists(rep_dir):
            mode_label = ("Standard" if args.no_correc else
                          "Constant" if args.fixed else "Adaptive")
            print(f"\n{console.PGM_NAM}{console.HGH}Restarting {mode_label} MDeNM "
                  f"calculations for {console.EXT}Replica {rep}{console.STD}"
                  f"{console.HGH} from {console.EXT}step {last_cycle}{console.STD}")

        correction_state = {}
        if os.path.exists(f"{rep_dir}/correction_state.json"):
            with open(f"{rep_dir}/correction_state.json", 'r') as f:
                correction_state = json.load(f)

        sim_runner.run_simulation(rep, last_cycle, end_loop, correction_state)


def cmd_append(args: Any, console: ConsoleConfig, mode_exciter: ModeExciter,
               param_storage: ParameterStorage) -> None:
    """
    Implements ``pyadmd append``: extend previously completed replicas by
    ``args.time`` additional picoseconds.

    Args:
        args: Parsed CLI arguments for the ``append`` subcommand.
        console: Console configuration for formatted output.
        mode_exciter: Shared ModeExciter instance.
        param_storage: Shared ParameterStorage instance.
    """
    print(f"{console.PGM_NAM}{console.TLE}Append previous pyAdMD simulation{console.STD}\n")

    additional_time = args.time

    params = param_storage.load_parameters()
    if params is None:
        sys.exit(1)

    args_dict          = params['args']
    if (args_dict.model.upper() in ('CA', 'HEAVY')
            and getattr(args_dict, 'mode_numbering', None) != MODE_NUMBERING):
        raise ValueError("Saved ENM run has no verified physical mode numbering; start a fresh run")
    factors            = params['factors']
    nm_parsed          = params['nm_parsed']
    original_end_loop  = params['end_loop']
    cwd                = params['cwd']

    managed_ensemble = load_ensemble(Path(cwd), {
        "count": args_dict.replicas, "modes": nm_parsed, "seed": args_dict.seed,
        "model": args_dict.model.lower(), "cutoff": getattr(args_dict, "cutoff", None),
    }) is not None

    n_steps           = args_dict.n_steps
    additional_steps  = int(additional_time / (n_steps * 0.002))
    new_end_loop      = original_end_loop + additional_steps
    args_dict.time    = args_dict.time + additional_time
    params['end_loop'] = new_end_loop

    input_dir = f"{cwd}/inputs"
    itype     = getattr(args_dict, 'source', 'NAMD').upper()

    psffile = f"{input_dir}/{args_dict.psffile.split('/')[-1]}"
    pdbfile = f"{input_dir}/{args_dict.pdbfile.split('/')[-1]}"

    if itype == 'NAMD':
        coorfile = f"{input_dir}/{args_dict.coorfile.split('/')[-1]}"
        velfile  = f"{input_dir}/{args_dict.velfile.split('/')[-1]}"
        xscfile  = f"{input_dir}/{args_dict.xscfile.split('/')[-1]}"
        strfile  = (f"{input_dir}/{args_dict.strfile.split('/')[-1]}"
                    if getattr(args_dict, 'strfile', None) else None)
        rstfile  = None
    else:
        rstfile  = f"{input_dir}/{args_dict.rstfile.split('/')[-1]}"
        coorfile = velfile = xscfile = None
        strfile  = (f"{input_dir}/{args_dict.strfile.split('/')[-1]}"
                    if getattr(args_dict, 'strfile', None) else None)

    energy    = args_dict.energy
    selection = args_dict.selection
    replicas  = args_dict.replicas

    try:
        ref_positions_ang, ref_box_nm, ref_vel_nm_ps = load_reference_state(input_dir)
        init_state = SystemState(
            positions_nm     = ref_positions_ang * 0.1,
            velocities_nm_ps = ref_vel_nm_ps,
            box_vectors_nm   = ref_box_nm,
        )
        print(f"{console.PGM_NAM}Reference state loaded from .npy files.")
    except FileNotFoundError:
        if itype == 'NAMD':
            print(f"{console.PGM_WRN}Reference state not found; "
                  "re-reading NAMD binary inputs.")
            init_state = NAMDInputReader.read_system(
                psffile, coorfile, velfile, xscfile)
            a, b, c = init_state.box_vectors_nm
            R = NAMDInputReader.align_box_to_x(a, b, c)
            init_state.positions_nm     = (R @ init_state.positions_nm.T).T
            init_state.velocities_nm_ps = (R @ init_state.velocities_nm_ps.T).T
            a_rot = R @ a;  a_rot[1] = 0.0;  a_rot[2] = 0.0
            b_rot = R @ b;  b_rot[2] = 0.0
            c_rot = R @ c
            init_state.box_vectors_nm = [a_rot, b_rot, c_rot]
        else:
            print(f"{console.PGM_WRN}Reference state not found; "
                  "reading OpenMM restart file.")
            init_state = OpenMMRestartReader.read_state(rstfile)

    if init_state.velocities_nm_ps is None:
        print(f"{console.PGM_WRN}Reference state has no velocities; "
              "reading original input files to recover them.")
        if itype == 'NAMD':
            _vel_state = NAMDInputReader.read_system(
                psffile, coorfile, velfile, xscfile)
            a, b, c = _vel_state.box_vectors_nm
            R = NAMDInputReader.align_box_to_x(a, b, c)
            init_state.velocities_nm_ps = (R @ _vel_state.velocities_nm_ps.T).T
        else:
            _vel_state = OpenMMRestartReader.read_state(rstfile)
            init_state.velocities_nm_ps = _vel_state.velocities_nm_ps
        del _vel_state

    init_pos_ang = init_state.positions_nm * 10.0
    sys_coor = make_reference_universe(psffile, init_pos_ang)
    sys_mass = sys_coor.atoms.masses
    n_atoms  = sys_coor.atoms.n_atoms
    sel_mass = sys_coor.atoms.select_atoms(selection).masses

    sim_runner = SimulationRunner(
        console, args_dict, cwd, input_dir, psffile, pdbfile, coorfile, velfile,
        xscfile, strfile, sys_coor, n_atoms, sys_mass, sel_mass, energy,
        mode_exciter, init_state=init_state,
    )

    replicas_to_extend = []
    for rep in range(1, replicas + 1):
        rep_dir = f"{cwd}/rep{rep}"
        if not os.path.exists(rep_dir):
            print(f"{console.PGM_WRN}{console.WRN}Replica {rep}{console.STD} "
                  "directory not found, skipping.")
            continue
        last_cycle = find_last_completed_cycle(rep_dir)
        if last_cycle < original_end_loop:
            print(f"{console.PGM_WRN}{console.WRN}Replica {rep}{console.STD} "
                  "hasn't completed the original simulation, skipping.")
            continue
        replicas_to_extend.append(rep)

    if not replicas_to_extend:
        print(f"{console.PGM_WRN}No replicas to extend. All replicas either "
              "don't exist or haven't completed the original simulation.")
        return

    if managed_ensemble:
        for rep in replicas_to_extend:
            bundle = latest_checkpoint(Path(cwd) / f"rep{rep}")
            if bundle is None or verify_checkpoint(bundle)["cycle"] != original_end_loop:
                raise ValueError(f"Replica {rep} has no verified checkpoint at the append boundary")
    param_storage.save_parameters(args_dict, factors, nm_parsed, new_end_loop, cwd)

    for rep in replicas_to_extend:
        rep_dir = f"{cwd}/rep{rep}"
        print(f"\n{console.PGM_NAM}{console.HGH}Extending {console.EXT}Replica {rep}"
              f"{console.STD}{console.HGH} for {console.EXT}{additional_time}"
              f"{console.STD}{console.HGH} picoseconds{console.STD}")

        correction_state = {}
        if os.path.exists(f"{rep_dir}/correction_state.json"):
            with open(f"{rep_dir}/correction_state.json", 'r') as f:
                correction_state = json.load(f)

        sim_runner.run_simulation(rep, original_end_loop, new_end_loop,
                                  correction_state)


def cmd_analyze(args: Any, console: ConsoleConfig) -> None:
    """
    Implements ``pyadmd analyze``: analyze either pyadmd replica
    trajectories or fel centroid production trajectories.

    Args:
        args: Parsed CLI arguments for the ``analyze`` subcommand.
        console: Console configuration for formatted output.
    """
    print(f"{console.PGM_NAM}{console.TLE}Analyze pyAdMD results{console.STD}\n")
    from pyadmd.analysis.analyzer import Analyzer

    analyzer = Analyzer(
        console,
        rough=args.rough,
        no_rmsd=args.no_rmsd,
        no_rg=args.no_rg,
        no_sasa=args.no_sasa,
        no_rmsf=args.no_rmsf,
        no_dssp=args.no_dssp,
        no_dccm=args.no_dccm,
        no_lmi=args.no_lmi,
        no_modeproj=args.no_modeproj,
        source=args.source,
    )
    if args.source == 'fel':
        analyzer.analyze_all_centroids()
    else:
        analyzer.analyze_all_replicas()


def cmd_fel(args: Any, console: ConsoleConfig,
            param_storage: ParameterStorage) -> None:
    """
    Implements ``pyadmd fel``: compute (or extend) the free energy
    landscape from completed aMDeNM replicas, or -- if ``--export-cluster``
    is set -- export a single already-computed cluster's membership (and
    optionally per-member PDBs) instead.

    Args:
        args: Parsed CLI arguments for the ``fel`` subcommand.
        console: Console configuration for formatted output.
        param_storage: Shared ParameterStorage instance.
    """
    params = param_storage.load_parameters()
    if params is None:
        sys.exit(1)

    if args.export_cluster is not None:
        print(f"{console.PGM_NAM}{console.TLE}Export Cluster{console.STD}\n")
        if not export_cluster(console, params, args):
            sys.exit(1)
        return

    print(f"{console.PGM_NAM}{console.TLE}Free Energy Landscape Calculation"
          f"{console.STD}\n")

    fe_calc = FreeEnergyCalculator(console, params, args)
    fe_calc.run()


def cmd_clean(console: ConsoleConfig, cwd: str) -> None:
    """
    Implements ``pyadmd clean``: erase all previous simulation setup and
    output files.

    Args:
        console: Console configuration for formatted output.
        cwd: Current working directory.
    """
    print(f"{console.PGM_NAM}{console.TLE}Clean previous pyAdMD setup files{console.STD}\n")

    files = os.listdir(cwd)
    for item in files:
        if item.endswith((".json", "summary.txt", ".out")):
            os.remove(os.path.join(cwd, item))
        if item.startswith(("rep", "analysis", "fel", "tools", "inputs")):
            shutil.rmtree(os.path.join(cwd, item), ignore_errors=True)

    print(f"{console.PGM_NAM}Erasing is done.\n")


def cmd_enm(args: Any, console: ConsoleConfig, enm_calculator: ENMCalculator) -> None:
    """
    Implements ``pyadmd enm``: standalone Elastic Network Model / normal
    mode analysis, independent of a ``pyadmd run``/``inputs/`` working
    directory (bare PDB in, own ``-o/--output`` folder out).

    Two mutually exclusive paths:

      - ``-w/--write-modes`` set: re-derive vector/trajectory files from a
        previously completed run's saved arrays, without recomputing the ENM.
      - Otherwise: full ENM computation from ``-i/--input``, then the same
        ``write_modes_from_files`` path used by ``-w``.

    Args:
        args: Parsed CLI arguments for the ``enm`` subcommand.
        console: Console configuration for formatted output.
        enm_calculator: Shared ENMCalculator instance.
    """
    analyzer = ENMAnalyzer(console)

    if args.write_modes is not None:
        if getattr(args, 'rtb', False):
            print(f"{console.PGM_WRN}--rtb has no effect with -w/--write-modes "
                  "(no diagonalization is performed on this path); ignoring.")
        print(f"{console.PGM_NAM}{console.TLE}Write ENM modes from a previous run{console.STD}\n")
        try:
            mode_numbers = analyzer.parse_mode_string(args.write_modes)
            analyzer.write_modes_from_files(
                output_folder=args.output,
                mode_numbers=mode_numbers,
                write_vectors=not args.no_vec,
                write_trajectories=not args.no_trj,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"{console.PGM_ERR}{exc}")
            sys.exit(1)
        return

    print(f"{console.PGM_NAM}{console.TLE}Elastic Network Model / Normal Mode Analysis{console.STD}\n")

    if not os.path.isfile(args.input):
        print(f"{console.PGM_ERR}Input PDB file {console.ERR}{args.input}{console.STD} not found.")
        sys.exit(1)

    output_folder = args.output
    os.makedirs(output_folder, exist_ok=True)

    base_name     = os.path.splitext(os.path.basename(args.input))[0]
    output_prefix = os.path.join(output_folder, base_name)
    model_type    = args.model.lower()
    prefix        = "ca" if model_type == "ca" else "heavy"
    if getattr(args, "rtb", False):
        raise ValueError("RTB cannot provide exact physical labels of the full Hessian")

    try:
        system, topology, positions = enm_calculator.create_system(
            args.input,
            model_type=model_type,
            cutoff=args.cutoff,
            spring_constant=args.spring_constant,
            output_prefix=output_prefix,
            selection=args.selection,
        )
        hessian    = enm_calculator.hessian_enm(system, positions)
        mw_hessian = enm_calculator.mass_weight_hessian(hessian, system)

        frequencies, modes, eigenvalues = enm_calculator.compute_normal_modes(
            mw_hessian, n_modes=args.max_modes, use_gpu=not args.no_gpu,
        )
    except Exception as exc:
        print(f"{console.PGM_ERR}ENM computation failed: {console.ERR}{exc}{console.STD}")
        traceback.print_exc()
        sys.exit(1)

    freq_file  = f"{output_prefix}_{prefix}_frequencies.npy"
    modes_file = f"{output_prefix}_{prefix}_modes.npy"
    np.save(freq_file, frequencies)
    np.save(modes_file, modes)
    np.save(f"{output_prefix}_{prefix}_eigenvalues.npy", eigenvalues)
    with open(f"{output_prefix}_{prefix}_mode_numbering.txt", "w") as stream:
        stream.write(MODE_NUMBERING + "\n")
    print(f"{console.PGM_NAM}Results saved to "
          f"{console.EXT}{output_prefix}_{prefix}_*.npy{console.STD} files.")

    admissible_labels = (np.flatnonzero(excitation_mask(eigenvalues)) + 1).tolist()
    n_available = len(admissible_labels)
    if n_available == 0:
        print(f"{console.PGM_ERR}No non-rigid modes were computed; nothing further to do.")
        sys.exit(1)

    try:
        if not args.no_collectivity:
            collectivity_file = f"{output_prefix}_{prefix}_collectivity.csv"
            analyzer.write_collectivity(frequencies, modes, system, collectivity_file,
                                        n_modes=min(20, n_available))

        if not args.no_contributions:
            contributions_file = f"{output_prefix}_{prefix}_contributions.png"
            analyzer.plot_mode_contributions(eigenvalues, contributions_file,
                                             n_modes=min(20, n_available))

        if not args.no_rmsf:
            rmsf_file = f"{output_prefix}_{prefix}_rmsf.png"
            analyzer.compute_rmsf_from_modes(system, eigenvalues, modes, topology,
                                             rmsf_file, n_modes=min(50, n_available))

        if not args.no_dccm:
            dccm_file = f"{output_prefix}_{prefix}_dccm.png"
            analyzer.compute_dccm_from_modes(system, eigenvalues, modes, topology,
                                             dccm_file, n_modes=min(50, n_available),
                                             use_gpu=not args.no_gpu)
    except Exception as exc:
        print(f"{console.PGM_ERR}Analysis step failed: {console.ERR}{exc}{console.STD}")
        traceback.print_exc()
        sys.exit(1)

    if args.no_vec and args.no_trj:
        print(f"{console.PGM_NAM}Skipping mode vector/trajectory writing "
              "(--no-vec and --no-trj both set).")
    else:
        mode_numbers = admissible_labels[:args.output_modes]
        try:
            analyzer.write_modes_from_files(
                output_folder=output_folder,
                mode_numbers=mode_numbers,
                write_vectors=not args.no_vec,
                write_trajectories=not args.no_trj,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"{console.PGM_ERR}{exc}")
            sys.exit(1)

    print(f"\n{console.PGM_NAM}ENM analysis complete. Results saved to "
          f"{console.EXT}{output_folder}{console.STD}.")
