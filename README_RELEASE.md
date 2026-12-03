# pyAdMD 3.6.2+harmonise.1

**Unofficial research distribution derived from pyAdMD v3.6.2**.

pyAdMD sets up, runs, and analyzes adaptive molecular dynamics with excited normal modes (aMDeNM). This source release preserves the original authorship and GPL-3.0-or-later license. See README.md for the inherited method and general CLI, INSTALLATION.md for the external force-field prerequisite, and PROVENANCE.md for the exact baseline.

Alpha harmonization and beta diversification are inherited. This derivative fixes their coordinate and velocity conventions, tracks rigid orientation of Q, preserves physical mode and original atom indices, and adds synchronized trajectory recovery and frozen initial ensembles.

The general command is pyadmd. tutorial/alanine_cuda.py is an optional CUDA case-study launcher with explicit input and output paths. tutorial/alanine_t7.py is a host-specific template with placeholder mount and UUID. It is outside the installed package and requires external inputs when used.
