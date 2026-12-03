"""Pure geometry helpers with no I/O or simulation-engine dependencies."""

import numpy as np
from MDAnalysis.analysis.align import rotation_matrix as mda_rotation_matrix

from pyadmd.modes.subspace import _check_weighted_geometry, _checked_svd_rotation


def _kabsch_align(mob: np.ndarray, ref: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform mass-weighted Kabsch (rigid-body) alignment of mobile onto reference structure.

    Computes the optimal rotation matrix that minimizes the mass-weighted root-mean-square
    deviation (RMSD) between two sets of coordinates. Uses pure numpy and MDAnalysis
    rotation_matrix function; no Universe objects required.

    Args:
        mob (np.ndarray): Mobile structure coordinates, shape (n, 3), in Ångströms.
        ref (np.ndarray): Reference structure coordinates, shape (n, 3), in Ångströms.
        masses (np.ndarray): Per-atom masses for weighting, shape (n,), in atomic mass units.

    Returns:
        tuple: Aligned coordinates in Ångströms and the rotation mapping row
            vectors from the mobile frame to the reference frame.

    Note:
        Both structures are first translated to their respective mass-weighted centers
        of mass before rotation. The final result is then translated to the reference
        center of mass.
    """
    if not np.isfinite(masses).all() or np.any(masses < 0.) or masses.sum() <= 0.:
        raise ValueError("Alignment masses must be finite, non-negative and have a positive sum")
    w = masses / masses.sum()
    ref_com = w @ ref
    mobile_centered = mob - w @ mob
    reference_centered = ref - ref_com

    # Validate before asking either solver for a rotation. A finite SVD
    # solution alone does not establish that its orientation is determined.
    fallback = _checked_svd_rotation(mobile_centered, reference_centered, w)
    rotation, _ = mda_rotation_matrix(mobile_centered, reference_centered, weights=masses)
    rotation = rotation.T
    if not np.isfinite(rotation).all():
        rotation = fallback
    return mobile_centered @ rotation + ref_com, rotation


def _validate_angular_reference(coords: np.ndarray, masses: np.ndarray) -> None:
    """Check the geometry of an aligned average before saving it as a reference."""
    w = masses / masses.sum()
    _check_weighted_geometry(coords - w @ coords, w, "new angular reference")
