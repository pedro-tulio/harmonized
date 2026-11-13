"""Command-line argument parsing for the pyadmd CLI."""

import argparse
import sys
from typing import List
from pyadmd.modes.subspace import validate_diversity

from pyadmd.console import ConsoleConfig


def _parse_mode_list(raw: str, flag: str) -> List[int]:
    """
    Parse a comma-separated list of normal mode numbers.

    Args:
        raw (str): Comma-separated mode numbers, e.g. ``"7,8,9"``.
        flag (str): Name of the originating CLI flag, used in error messages.

    Returns:
        list[int]: Mode numbers in the order given.

    Raises:
        ValueError: If any token is not an integer or the list is empty.
    """
    try:
        modes = [int(tok.strip()) for tok in raw.split(',') if tok.strip()]
    except ValueError:
        raise ValueError(f"{flag} must be a comma-separated list of integers (got '{raw}').")
    if not modes:
        raise ValueError(f"{flag} must contain at least one mode number.")
    return modes


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for the pyAdMD analysis tool.

    This function sets up the argument parser with subcommands for different
    operational modes of the pyAdMD tool, including running simulations,
    restarting, appending, analyzing, and cleaning.

    Returns:
        argparse.Namespace: Object containing parsed command-line arguments

    Raises:
        SystemExit: If invalid arguments are provided or help is requested
    """
    console = ConsoleConfig()

    parser = argparse.ArgumentParser(prog="pyadmd", description=console.MESSAGE)
    subparsers = parser.add_subparsers(dest='option', help='Available commands')

    #################
    # RUN subparser #
    #################

    opt_run = subparsers.add_parser('run', help="Setup and run simulations")

    # Required arguments for run
    run_required = opt_run.add_argument_group('Required arguments')
    run_required.add_argument('-src', '--source', action="store", type=str.upper,
                             required=True, choices=["NAMD", "OPENMM"],
                             help="Input engine type: NAMD (binary .coor/.vel/.xsc) or "
                                  "OPENMM (XML restart .rst)")
    run_required.add_argument('-m', '--model', action="store", type=str.upper,
                             default="CA", required=True, choices=["CA", "HEAVY", "CHARMM"],
                             help="Compute ENM or use pre-computed CHARMM normal mode file (default: CA)")
    run_required.add_argument('-psf', '--psffile', action="store", type=str, required=True,
                             help="PSF topology file")
    run_required.add_argument('-pdb', '--pdbfile', action="store", type=str, required=True,
                             help="PDB structure file")

    # NAMD-mode inputs (required when -src NAMD)
    run_namd = opt_run.add_argument_group('NAMD input files (required when -src NAMD)')
    run_namd.add_argument('-coor','--coorfile', action="store", type=str, default=None,
                         help="NAMD binary coordinates file (.coor)")
    run_namd.add_argument('-vel', '--velfile', action="store", type=str, default=None,
                         help="NAMD binary velocities file (.vel)")
    run_namd.add_argument('-xsc', '--xscfile', action="store", type=str, default=None,
                         help="NAMD extended system configuration file (.xsc)")
    run_namd.add_argument('-str', '--strfile', action="store", type=str, default=None,
                         help="CHARMM-style stream file for box info and force-field parameters "
                              "(required in NAMD mode; optional in OPENMM mode)")

    # OpenMM-mode inputs (required when -src OPENMM)
    run_openmm = opt_run.add_argument_group('OpenMM input files (required when -src OPENMM)')
    run_openmm.add_argument('-rst', '--rstfile', action="store", type=str, default=None,
                            help="OpenMM XML restart file (.rst) written by XmlSerializer.serialize(state) "
                                 "with getPositions=True, getVelocities=True")

    # Optional arguments for run
    run_optional = opt_run.add_argument_group('Optional arguments')
    run_optional.add_argument('-mod', '--modefile', action="store", type=str,
                             help="CHARMM normal mode file (required when type is CHARMM)")
    run_optional.add_argument('-nm', '--modes', action="store", type=str, default="7,8,9", metavar='MODES',
                             help="Normal modes to excite separated by commas (default: 7,8,9)")
    run_optional.add_argument('-ek', '--energy', action="store", type=float, default=2, metavar='KCAL/MOL',
                             help="Excitation energy (default: 2 kcal/mol)")
    run_optional.add_argument('-t', '--time', action="store", type=int, default=250, metavar='PS',
                             help="Total simulation time (default: 250 ps)")
    run_optional.add_argument('-sel', '--selection', action="store", type=str, default="protein or nucleic",
                             help="Atom selection to apply the energy injection (default: protein or nucleic)")
    run_optional.add_argument('-rep', '--replicas', action="store", type=int, default=10, metavar='N',
                             help="Number of aMDeNM replicas to run (default: 10)")
    run_optional.add_argument('-seed', '--seed', action="store", type=int, default=42,
                             help="Random seed for the uniform mode-combination generation (default: 42)")
    run_optional.add_argument('--cycle-steps', action="store", type=int, default=50, metavar='N',
                             help="MD steps per adaptive/constant excitation cycle "
                                  "(default: 50; with a 2 fs timestep, 50 = 0.1 ps). "
                                  "Ignored with --no-correc (fixed at 1000 steps = 2 ps)")
    run_optional.add_argument('--nh-frequency', action="store", type=float, default=1.0, metavar='PS⁻¹',
                             help="Nose-Hoover thermostat coupling frequency in ps⁻¹ (default: 1.0)")

    # Flags for run
    run_flags = opt_run.add_argument_group('Flags')
    run_flags.add_argument('-n', '--no-correc', action='store_true',
                          help='Compute standard MDeNM calculations')
    run_flags.add_argument('-f', '--fixed', action='store_true',
                          help='Disable excitation vector correction and keep constant excitation energy injections')
    run_flags.add_argument('-r', '--recalc', action='store_true',
                          help='Recompute ENM modes instead of correcting excitation direction when needed')
    run_flags.add_argument('--full-ener', action='store_true',
                          help='Write per-term energy decomposition (BOND, ANGLE, DIHED, etc.) '
                               'to rep{N}_ener_decomp.log each cycle')
    run_flags.add_argument('--rtb', action='store_true',
                          help='Use RTB reduction for ENM diagonalization. '
                               'Also applies to any --recalc ENM recomputation mid-run.')

    # Adaptive ENM recalculation options (only meaningful with -r/--recalc)
    run_recalc = opt_run.add_argument_group('ENM recalculation options (require -r/--recalc)')
    run_recalc.add_argument('--recalc-method', action="store", type=str.lower,
                            default="random", choices=["random", "harmonized"], metavar='METHOD',
                            help="Excitation direction update after ENM recalculation: "
                                 "'random' draws a new random mode combination (default); "
                                 "'harmonized' tracks the active subspace inside a larger "
                                 "search subspace and transports the corrected direction Q "
                                 "(SVD of the subspace overlap, Procrustes harmonization)")
    run_recalc.add_argument('--subspace-search-modes', action="store", type=str, default=None, metavar='MODES',
                            help="Comma-separated ENM modes defining the larger search "
                                 "subspace M for --recalc-method harmonized; must contain "
                                 "every mode given in -nm (default: same modes as -nm)")
    run_recalc.add_argument('--subspace-alpha', action="store", type=float, default=1.0, metavar='ALPHA',
                            help="Mixing factor for --recalc-method harmonized, in [0, 1]: "
                                 "Q_final = norm[(1-alpha)*Q_corr + alpha*Q_harm] "
                                 "(default: 1.0)")


    run_recalc.add_argument('--subspace-beta', type=float, default=0.0, metavar='BETA',
                            help="Weight of the transverse mixture; 0 disables it (default). "
                                 "Requires finite beta >= 0 and the whole ENM selection; beta may exceed alpha.")
    run_recalc.add_argument("--subspace-beta-count", type=int, default=3, metavar="COUNT",
                            help="Number of supplementary directions (default: 3; ignored if beta is 0). "
                                 "Search reservoir must contain at least active count + COUNT modes.")

    #####################
    # RESTART subparser #
    #####################

    subparsers.add_parser('restart', help="Restart unfinished simulations")


    ####################
    # APPEND subparser #
    ####################

    opt_apnd = subparsers.add_parser('append', help="Extend previously computed simulations")
    opt_apnd.add_argument('-t', '--time', action="store", type=int, required=True, default=100, metavar='PS',
                         help="Simulation time to append (default: 100 ps)")


    ###################################
    # FREE ENERGY LANDSCAPE subparser #
    ###################################

    opt_fe = subparsers.add_parser(
        'fel',
        help="Compute free energy landscapes"
    )

    # Optional skip flags for FEL
    fe_params = opt_fe.add_argument_group('Optional parameters')
    fe_params.add_argument(
        '-c', '--cutoff', type=float, default=1.0, metavar='Å',
        help='GROMOS RMSD clustering cutoff in Å (default: 1.0)')
    fe_params.add_argument(
        '-d', '--deexcite', type=int, default=200, metavar='PS',
        help='Total de-excitation MD length per centroid in ps, split over 4 '
             'restraint phases (default: 200)')
    fe_params.add_argument(
        '-p', '--production', type=int, default=800, metavar='PS',
        help='Unrestrained production MD length per centroid in ps (default: 800)')
    fe_params.add_argument(
        '-nm', '--modes', type=str, default=None, metavar='MODES',
        help='Comma-separated mode indices for FEL projection '
             '(default: same as run, e.g. 7,8,9)')
    fe_params.add_argument(
        '--modes-2d', type=str, default=None, metavar='PAIRS',
        help='Mode pairs for 2D FEL plots as space-separated "m1,m2" tokens '
             '(default: all pairwise combinations of --modes, e.g. "7,8 7,9 8,9")')
    fe_params.add_argument(
        '-b', '--bins', type=int, default=100, metavar='N',
        help='Number of histogram bins for FEL (default: 100)')
    fe_params.add_argument(
        '-T', '--temp', type=float, default=303.15, metavar='K',
        help='Temperature for kBT scaling (default: 303.15 K)')
    fe_params.add_argument(
        '-s', '--sel', type=str, default="protein and name CA",
        metavar='SEL',
        help='Atom selection for GROMOS RMSD clustering '
             '(default: "protein and name CA")')
    fe_params.add_argument(
        '--max-centroids', type=int, default=50, metavar='N',
        help='Maximum number of centroids submitted to MD (default: 50)')

    # Exporting flags for FEL
    fe_export = opt_fe.add_argument_group(
        'Cluster inspection (skips the FEL protocol entirely when used)')
    fe_export.add_argument(
        '--export-cluster', type=int, default=None, metavar='FRAME',
        help='Export the member frame list for one cluster, identified by '
             'its centroid_frame value from clustering_summary.csv. '
             'Requires a completed fel run. Writes '
             'fel/exports/cluster_frame{FRAME}/members.csv.')
    fe_export.add_argument(
        '--dump-pdb', action='store_true',
        help='With --export-cluster, also write one PDB file per member '
             'frame to fel/exports/cluster_frame{FRAME}/pdbs/.')


    ######################
    # ANALYSIS subparser #
    ######################

    opt_analyze = subparsers.add_parser('analyze', help="Analyze simulation results and generate plots")
    opt_analyze.add_argument('-src', '--source', action="store", type=str.lower,
                            default="pyadmd", choices=["pyadmd", "fel"],
                            help="Trajectory source to analyze: 'pyadmd' for rep{N}.dcd "
                                 "replica trajectories (default), or 'fel' for "
                                 "centroid production trajectories from a completed "
                                 "'fel' run")
    opt_analyze.add_argument('-r', '--rough', action='store_true',
                            help='Perform rough analysis (every 5ps instead of every frame)')

    # Optional skip flags for analysis
    analyze_skip = opt_analyze.add_argument_group('Skip flags (disable individual analyses)')
    analyze_skip.add_argument('--no-rmsd', action='store_true',
                              help='Skip RMSD calculation')
    analyze_skip.add_argument('--no-rg', action='store_true',
                              help='Skip radius of gyration calculation')
    analyze_skip.add_argument('--no-sasa', action='store_true',
                              help='Skip SASA and hydrophobic exposure calculation')
    analyze_skip.add_argument('--no-rmsf', action='store_true',
                              help='Skip RMSF calculation')
    analyze_skip.add_argument('--no-dssp', action='store_true',
                              help='Skip secondary structure (DSSP) calculation')
    analyze_skip.add_argument('--no-dccm', action='store_true',
                              help='Skip DCCM (dynamic cross-correlation matrix) calculation')
    analyze_skip.add_argument('--no-lmi', action='store_true',
                              help='Skip LMI (Linear Mutual Information) calculation')
    analyze_skip.add_argument('--no-modeproj', action='store_true',
                              help='Skip mode-projection analysis')


    #################
    # ENM subparser #
    #################

    opt_enm = subparsers.add_parser(
        'enm',
        help="Compute an Elastic Network Model / normal mode analysis"
    )

    enm_required = opt_enm.add_argument_group(
        'Required (unless -w/--write-modes is used)')
    enm_required.add_argument(
        '-i', '--input', action="store", type=str, default=None,
        help='Input PDB file')

    # Optional skip flags for ENM
    enm_optional = opt_enm.add_argument_group('Optional parameters')
    enm_optional.add_argument(
        '-o', '--output', action="store", type=str, default='output',
        help='Output folder name (default: output)')
    enm_optional.add_argument(
        '-m', '--model', action="store", type=str.upper, default="CA",
        choices=["CA", "HEAVY"],
        help='Model type: CA (Cα-only) or HEAVY (heavy atoms) (default: CA)')
    enm_optional.add_argument(
        '-sel', '--selection', action="store", type=str, default="protein or nucleic",
        help='Atom selection to build the ENM (default: "protein or nucleic")')
    enm_optional.add_argument(
        '-c', '--cutoff', type=float, default=None, metavar='Å',
        help='Interaction cutoff distance in Å '
             '(default: 15.0 for CA, 12.0 for HEAVY)')
    enm_optional.add_argument(
        '-k', '--spring-constant', type=float, default=1.0, metavar='K',
        help='ENM harmonic spring constant in kcal/mol/Å² (default: 1.0)')
    enm_optional.add_argument(
        '--max-modes', type=int, default=None, metavar='N',
        help='Number of non-rigid-body vibrational modes to compute '
             '(default: 50)')
    enm_optional.add_argument(
        '--output-modes', type=int, default=10, metavar='N',
        help='Number of modes to write vectors/trajectories/collectivity/'
             'contributions for (default: 10)')
    enm_optional.add_argument(
        '-w', '--write-modes', metavar='MODES', default=None,
        help='Write mode vectors/trajectories from a previous ENM run. '
             'Accepts comma-separated integers and inclusive ranges '
             '(start:end), e.g. "26,41" "7:10" "42,44:50". Requires '
             '-o/--output pointing to an existing output directory. ')
    enm_optional.add_argument(
        '--rtb', action='store_true',
        help='Use RTB reduction for ENM diagonalization. '
            'Also applies to any --recalc ENM recomputation mid-run.')

    # Optional skip flags for ENM
    enm_flags = opt_enm.add_argument_group('Skip flags (disable individual outputs)')
    enm_flags.add_argument('--no-vec', action='store_true',
                          help='Skip writing mode vectors')
    enm_flags.add_argument('--no-trj', action='store_true',
                          help='Skip writing mode trajectories')
    enm_flags.add_argument('--no-collectivity', action='store_true',
                          help='Skip collectivity calculation')
    enm_flags.add_argument('--no-contributions', action='store_true',
                          help='Skip mode contributions plot')
    enm_flags.add_argument('--no-rmsf', action='store_true',
                          help='Skip NMA-predicted RMSF plot')
    enm_flags.add_argument('--no-dccm', action='store_true',
                          help='Skip NMA-predicted DCCM plot')
    enm_flags.add_argument('--no-gpu', action='store_true',
                          help='Disable GPU acceleration (DCCM only; '
                               'diagonalization GPU use is controlled '
                               'separately)')


    ###################
    # CLEAN subparser #
    ###################

    subparsers.add_parser('clean', help="Erase all previous simulation files")

    # Parse arguments
    args = parser.parse_args()

    # Check if no arguments were provided
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    # Check if a subcommand was provided but no additional arguments
    if hasattr(args, 'option') and len(sys.argv) == 2:
        if args.option == 'run':
            opt_run.print_help()
        elif args.option == 'append':
            opt_apnd.print_help()

    # Validate conditional requirements
    if hasattr(args, 'option') and args.option == 'run':
        if args.model == 'CHARMM' and not args.modefile:
            opt_run.error("The -mod/--modefile argument is required when -m/--model is CHARMM")

    if hasattr(args, 'option') and args.option == 'run':
        if args.model == 'CHARMM' and args.recalc:
            opt_run.error("ENM recalculation is not compatible with CHARMM normal modes")

    if hasattr(args, 'option') and args.option == 'run':
        if args.model == 'CHARMM' and args.rtb:
            opt_run.error("RTB (--rtb) is not compatible with -m CHARMM; RTB operates on the "
                          "ENM Hessian, not on precomputed CHARMM modes.")

    # Validate numeric run parameters
    if hasattr(args, 'option') and args.option == 'run':
        if args.cycle_steps < 1:
            opt_run.error("--cycle-steps must be a positive integer")
        if args.nh_frequency <= 0.0:
            opt_run.error("--nh-frequency must be positive")

    # Validate ENM recalculation options (fail fast, before any simulation starts)
    if hasattr(args, 'option') and args.option == 'run':
        if args.subspace_beta_count < 1:
            opt_run.error("--subspace-beta-count must be a positive integer")
        if args.subspace_beta != 0 and args.model == 'CHARMM':
            opt_run.error("--subspace-beta requires an ENM model (CA or HEAVY)")
        if args.subspace_beta != 0 and args.recalc_method != 'harmonized':
            opt_run.error("--subspace-beta requires --recalc-method harmonized")
        if args.recalc_method == 'harmonized':
            if not args.recalc:
                opt_run.error("--recalc-method harmonized requires -r/--recalc")
            if not 0.0 <= args.subspace_alpha <= 1.0:
                opt_run.error("--subspace-alpha must be between 0 and 1")
            try:
                active = _parse_mode_list(args.modes, "-nm/--modes")
                search = (_parse_mode_list(args.subspace_search_modes, "--subspace-search-modes")
                          if args.subspace_search_modes is not None else list(active))
            except ValueError as exc:
                opt_run.error(str(exc))
            if len(set(search)) != len(search):
                opt_run.error("--subspace-search-modes contains duplicate mode numbers")
            if len(search) < len(active):
                opt_run.error(f"the search subspace must satisfy M >= m "
                              f"(got M={len(search)}, m={len(active)})")
            missing = [n for n in active if n not in search]
            if missing:
                opt_run.error(f"every mode given in -nm must be contained in "
                              f"--subspace-search-modes; missing: {missing}")
            try:
                validate_diversity(args.subspace_alpha, args.subspace_beta, active, search,
                                   args.subspace_beta_count)
            except ValueError as exc:
                opt_run.error(str(exc))
        else:
            if args.subspace_search_modes is not None or args.subspace_alpha != 1.0:
                opt_run.error("--subspace-search-modes and --subspace-alpha require "
                              "--recalc-method harmonized")

    # Validate input-engine-specific file requirements
    if hasattr(args, 'option') and args.option == 'run':
        if args.source == 'NAMD':
            missing = [flag for flag, val in [("-coor", args.coorfile),
                                               ("-vel",  args.velfile),
                                               ("-xsc",  args.xscfile),
                                               ("-str",  args.strfile)]
                       if val is None]
            if missing:
                opt_run.error(
                    f"The following arguments are required in NAMD mode: "
                    f"{', '.join(missing)}"
                )
        elif args.source == 'OPENMM':
            if args.rstfile is None:
                opt_run.error(
                    "The -rst/--rstfile argument is required when -src is OPENMM"
                )

    # Validate fel cluster-inspection flags
    if hasattr(args, 'option') and args.option == 'fel':
        if args.dump_pdb and args.export_cluster is None:
            opt_fe.error("--dump-pdb requires --export-cluster FRAME")

    # Validate enm requirements
    if hasattr(args, 'option') and args.option == 'enm':
        if args.write_modes is None and args.input is None:
            opt_enm.error(
                "argument -i/--input is required for normal ENM computation "
                "(omit -i only when using -w/--write-modes)"
            )

    return args
