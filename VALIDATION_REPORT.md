# Validation report

## Method coverage

The tests check physical ENM numbering, original atom mapping, cutoff forwarding and restart checks, mass-weighted excitation, reference-frame consistency, stable beta reservoir tracking, fixed rigid-Q tracking, and synchronized trajectory/checkpoint recovery. A retained protein fixture compares native ENM blocks with an independent Tirion pair-block construction over the same contact set. The native ENM cutoffs and short-contact rules are distinct from the explicit 8 Angstrom alanine Tirion case.

Corrections use the accepted angular event to trigger a new spectrum. Alpha transports Q through the harmonized basis. Beta extends that inherited update through a tracked transverse reservoir. A uses both. B keeps angular correction and alpha, without beta. Corrected C uses rigid tracking and energy maintenance with mass-weighted-q-v1, without angular correction, ENM rebuilding or beta. Checkpoints bind settings, adaptive states and trajectory offsets; validate the native OpenMM platform and compatibility before binary restart. Portable equilibrium state inputs are used for fresh simulations.

## Historical alanine validation

At 0.1875 kcal/mol, each protocol used 24 frozen initial directions for 250 ps each. The 72 trajectories represent 18 ns. They each reached 2,500 cycles and 125,000 steps. Both DCD streams agreed, and all 144 retained CUDA checkpoints were read back. The pooled 15-degree Ramachandran coverage was 215 / 215 / 218 cells for A / B / C, with 12 / 9 / 0 accepted corrections. Phi/psi series agreed across the three protocols for 18 of 24 directions. The small test does not establish a general beta advantage or equilibrium occupations. The complete report is stored separately under resultats_essentiels/alanine/.

## Release checks

The installation and test transcript distributed alongside the archives records fresh checks and skipped tests. CUDA integration uses externally supplied equilibrium inputs and sealed ensembles when available. These assets are outside the source archives. CPU tests in the release dependency configuration do not certify CPU-only installation without CuPy or CUDA-related wheels.
