# Derived changelog

Baseline: official pyAdMD v3.6.2. Alpha harmonization and beta diversification are inherited.

## Scientific correctness
- Reference frames and mass-weighted excitation.
- Physical ENM mode labels and original atom mapping.
- Perturbation tests for successive harmonization, stable reservoir tracking, rigid-motion-invariant angular correction, and event-driven Q rotation.
- Protein atom mapping and cutoff propagation across initialization, recalculation and restart.

## Reproducibility and validation
- Synchronized trajectory segments, journals and OpenMM/adaptive checkpoints.
- Immutable initial ensembles and independent replica selection.
- Alanine-specific mass-weighted Tirion ENM, CUDA restart validation, configurable energy and matched control protocols.
- The T7 launcher is a host-specific example. The release template uses placeholders.

## Development commits
- 286787a Align harmonized excitation frames and mass-weighted velocities
- 3af8971 Preserve physical ENM mode numbering
- 43d763b Map initial ENM excitation using system atom indices
- 005cbc6 Test harmonized Q frame conventions and successive ENM updates
- ecce06a Stabiliser le suivi du réservoir bêta
- 10bd601 Rendre la correction angulaire invariante aux mouvements rigides
- e5dcb5a Track molecular rigid-body rotation of Q by default
- 55c484b Add configurable trajectories and synchronized OpenMM checkpoints
- b09e395 Fix protein ENM atom mapping and propagate cutoff through run
- 23d0c1f Add CUDA alanine launcher with mass-weighted Tirion ENM and checkpoint recovery
- f1f6998 Persist initial mode combinations and separate replica selection
- 319f589 Add guarded T7 alanine campaign launcher
- 4b6c5c5 Configure and validate excitation energy for T7 alanine pilots
- 5e86938 Add alpha-only and rigid-Q control protocols for alanine
- e153cc1 Fix mass-weighted Q excitation for rigid-only alanine control
