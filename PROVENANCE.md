# Provenance

- Original project: Pedro Tulio Resende-Lara, https://github.com/pedro-tulio/pyadmd.
- Official baseline: v3.6.2, upstream commit 24f2ab4c2b5dae4c7c434aaf770f0a49ee1d821f.
- The local root snapshot b83388fecba82fa47c74772539f1630fc20055d4 matches that upstream tree file for file. Its Git ancestry is independent.
- Development branch feat/trajectory-checkpoints, HEAD e153cc154a5699fa47729007a81b0c00d1743744. CHANGELOG_DERIVED.md lists all 15 development commits.
- The release includes worktree changes in tests/test_enm_numbering.py and tests/test_trajectory_checkpoints.py, plus tests/test_tirion_protein.py.
- Release-copy changes are version metadata, documentation and packaging selection. The host-specific T7 example and its test use generic path/UUID placeholders. Scientific modules match the development tree except the version string in __init__.py. LICENSE and inherited attribution are preserved.

## Third-party resources

The upstream tree contains a CHARMM parameter ZIP and binary tutorial system files. Redistribution permission for the exact supplied parameter bundle and the tutorial data was not established from their file notices and public download documentation. These assets and locally generated alanine fixtures are omitted. The inherited pyAdMD CHARMM driver remains included. The original project license is preserved for pyAdMD; it does not establish permission for the omitted assets. Optional reference graphics and publication workflows are omitted. No production trajectories, binary checkpoints, personal reports, caches, or Git internals are included.
