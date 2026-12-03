# Installation

Use Python 3.12 or later in an isolated environment. The inherited dependency configuration requests OpenMM with its CUDA 12 extra, CuPy for CUDA 12, and the scientific dependencies declared in pyproject.toml. For CUDA validation, use an NVIDIA driver compatible with the installed CUDA libraries. CuPy is imported when the ENM calculator loads. CPU tests with the declared dependencies are distinct from an installation without CUDA dependencies; the latter is outside the validated configuration.

    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install /absolute/path/to/pyadmd-3.6.2+harmonise.1.tar.gz
    python -m pip check
    python -c 'import pyadmd; print(pyadmd.__version__)'
    pyadmd --help
    python -c 'import openmm as m; print([m.Platform.getPlatform(i).getName() for i in range(m.Platform.getNumPlatforms())])'

Run the import and CLI checks outside the source directory. For tests, extract the archive and run python -m unittest discover -s tests from its root. The optional CUDA tests use PYADMD_ALANINE_INPUTS (external directory with system.xml, state.xml, solvated.psf and equilibrated.pdb) and PYADMD_ALANINE_STUDY_INPUTS (external campaign root containing those inputs plus the sealed historical ensemble). The tests use temporary outputs. Unset both variables for the CPU test run.

## CHARMM parameters

The pyAdMD CHARMM driver wrt-nm.mdu is included. Workflows using the native CHARMM parameter bundle require an authorized copy of charmm_toppar.zip, with charmm_toppar/ at the archive root. Put it in the run's inputs/ directory before initializing the run. The existing loader uses that copy directly. Its packaged fallback requires the archive as a package resource and is unavailable in this release. Obtain parameter files through their [official source](https://mackerell.umaryland.edu/charmm_ff.shtml) and verify file names, version and layout for the intended topology. The [CHARMM-GUI Toppar documentation](https://www.charmm-gui.org/?doc=toppar) describes the file families. The optional alanine CUDA launcher reads an externally supplied serialized OpenMM system.

The optional upstream CHARMM driver uses fixed /tmp/lines.txt and /tmp/temp.txt paths. Run that driver serially or with isolated temporary namespaces. The T7 launcher requires Linux findmnt and an explicitly configured mount and UUID. These constraints do not apply to general CLI installation.
