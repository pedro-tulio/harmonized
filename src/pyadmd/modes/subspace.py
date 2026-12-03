"""Normal-mode subspace harmonization and transport of the excitation direction."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SubspaceResult:
    """
    Container for the outputs of ``harmonize_and_transport``.

    Attributes:
        q_new (np.ndarray): Final excitation direction Q_final, shape
            (n_atoms, 3), unit norm.
        harmonized_modes (np.ndarray): Harmonized m-dimensional basis V_harm,
            shape (m, n_atoms, 3), orthonormal. Expressed in the frame of the
            old coordinates (``old_coords``), i.e. after the Kabsch rotation
            of the new modes.
        singular_values (np.ndarray): Singular values of the overlap matrix
            U^T V, shape (m,), clipped to [0, 1] and sorted in descending
            order. They are the cosines of the principal angles.
        principal_angles_deg (np.ndarray): Principal angles between the old
            active subspace and the matched subspace, shape (m,), in degrees.
        omega (float): Global overlap indicator, the mean of the squared
            singular values.
        rotation (np.ndarray): Kabsch rotation matrix R, shape (3, 3), that
            superposes the new coordinates onto the old ones (applied as
            ``new_modes @ R``).
        matching_coefficients (np.ndarray): Coefficients of the M search modes
            in each of the m matched directions, shape (M, m).
    """
    q_new: np.ndarray
    harmonized_modes: np.ndarray
    singular_values: np.ndarray
    principal_angles_deg: np.ndarray
    omega: float
    rotation: np.ndarray
    matching_coefficients: np.ndarray


def _orthonormal_columns(modes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the reduced QR factors of a set of mode vectors.

    Each mode is flattened (atom-major: x, y, z per atom) into a column and
    the columns are orthonormalized by reduced QR decomposition.

    Args:
        modes (np.ndarray): Mode vectors, shape (k, n_atoms, 3).

    Returns:
        tuple: Orthonormal basis (3 * n_atoms, k) and triangular factor (k, k).

    Raises:
        ValueError: If ``modes`` does not have shape (k, n_atoms, 3).
    """
    modes = np.asarray(modes, dtype=float)
    if modes.ndim != 3 or modes.shape[2] != 3:
        raise ValueError("modes must have shape (k, n_atoms, 3)")
    a = modes.reshape(modes.shape[0], -1).T
    return np.linalg.qr(a, mode="reduced")


# Relative to the largest singular value of the centered weighted coordinates.
_ALIGNMENT_GEOMETRY_RTOL = 1e-8
# The covariance multiplies two coordinate sets. A separate floor limits
# loss of precision in the inferred orientation without requiring rank three.
_ALIGNMENT_COVARIANCE_RTOL = 1e-12


class IndeterminateAlignmentError(ValueError):
    """The weighted point sets do not determine a stable proper rotation."""


def _check_weighted_geometry(centered: np.ndarray, weights: np.ndarray, label: str) -> None:
    """Require at least two independent directions in a centered point set."""
    singular = np.linalg.svd(centered * np.sqrt(weights[:, None]), compute_uv=False)
    tolerance = _ALIGNMENT_GEOMETRY_RTOL * singular[0] if singular.size else 0.
    rank = np.count_nonzero(singular > tolerance)
    if rank < 2:
        raise IndeterminateAlignmentError(
            f"Indeterminate rotation: {label} weighted geometry rank {rank} < 2 "
            f"(singular values={singular.tolist()}, tolerance={tolerance:.3g})"
        )


def _checked_svd_rotation(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Fit a proper rotation after checking centered, normalized weighted geometry."""
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Alignment coordinates must be finite")
    _check_weighted_geometry(x, weights, "mobile")
    _check_weighted_geometry(y, weights, "reference")

    covariance = (x * weights[:, None]).T @ y
    u, singular, vt = np.linalg.svd(covariance)
    tolerance = _ALIGNMENT_COVARIANCE_RTOL * singular[0]
    rank = np.count_nonzero(singular > tolerance)
    if rank < 2:
        raise IndeterminateAlignmentError(
            f"Indeterminate rotation: weighted covariance rank {rank} < 2 "
            f"(singular values={singular.tolist()}, tolerance={tolerance:.3g})"
        )

    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        if singular[1] - singular[2] <= tolerance:
            raise IndeterminateAlignmentError(
                "Indeterminate proper rotation: reflection correction has no unique axis "
                f"(singular values={singular.tolist()}, tolerance={tolerance:.3g})"
            )
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def kabsch_rotation(mobile: np.ndarray,
                    reference: np.ndarray,
                    weights: np.ndarray | None = None) -> np.ndarray:
    """
    Compute the weighted Kabsch rotation superposing a structure onto a reference.

    Both structures are centered on their weighted centers; the optimal
    proper rotation is obtained from the SVD of their weighted covariance
    matrix. Rotation only: the translation is not returned.

    Args:
        mobile (np.ndarray): Mobile coordinates, shape (n_atoms, 3).
        reference (np.ndarray): Reference coordinates, shape (n_atoms, 3).
        weights (np.ndarray, optional): Per-atom weights (e.g. atomic masses),
            shape (n_atoms,), non-negative with a positive sum. Defaults to
            uniform weights.

    Returns:
        np.ndarray: Rotation matrix R, shape (3, 3), with determinant +1, such
            that ``(mobile - com_mobile) @ R`` best matches
            ``reference - com_reference``. The same R rotates any vector
            attached to the mobile structure (e.g. normal mode vectors) into
            the reference frame.

    Raises:
        ValueError: If the coordinate arrays differ in shape or are not
            (n_atoms, 3), or if ``weights`` has a wrong length, negative
            entries, or a non-positive sum.
        IndeterminateAlignmentError: If no stable proper rotation is determined.
    """
    mobile = np.asarray(mobile, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError("mobile/reference must both have shape (n_atoms, 3)")

    if weights is None:
        weights = np.ones(mobile.shape[0], dtype=float)

    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) != mobile.shape[0]:
        raise ValueError("weights must contain one value per selected atom")
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or weights.sum() <= 0.0:
        raise ValueError("weights must be finite, non-negative and have a positive sum")

    weights = weights / weights.sum()

    cm = np.sum(mobile * weights[:, None], axis=0)
    cr = np.sum(reference * weights[:, None], axis=0)

    x = mobile - cm
    y = reference - cr

    return _checked_svd_rotation(x, y, weights)


def harmonize_and_transport(old_modes: np.ndarray,
                            new_modes: np.ndarray,
                            q_old: np.ndarray,
                            old_coords: np.ndarray,
                            new_coords: np.ndarray,
                            masses: np.ndarray | None = None,
                            alpha: float = 1.0, *,
                            _rotation: np.ndarray | None = None) -> SubspaceResult:
    """
    Track an old active subspace inside a new search subspace and transport Q.

    ``old_modes`` defines the active subspace U_m (dimension m) and
    ``new_modes`` the new ENM search subspace V_M (dimension M >= m), both in
    the same mass-weighted coordinate space and on the same atoms. The method:

      1. Superposes the new structure onto the old one (mass-weighted Kabsch)
         and rotates the new modes into the old frame.
      2. Orthonormalizes both bases by QR and forms the m x M overlap matrix
         S = U^T V, decomposed by thin SVD (S = L Sigma R^T). The singular
         values are the cosines of the principal angles.
      3. Selects the best m-dimensional part of V_M, V_match = V R_m, and
         orients it by Procrustes harmonization, V_harm = V_match L^T. The
         selected subspace is unchanged: span(V_harm) = span(V_match).
      4. Projects Q onto span(V_harm) and renormalizes (Q_harm) when alpha is positive.
      5. Mixes, Q_final = norm[(1 - alpha) Q + alpha Q_harm].

    Args:
        old_modes (np.ndarray): Old active subspace U_m, shape (m, n_atoms, 3).
        new_modes (np.ndarray): New search subspace V_M, shape
            (M, n_atoms, 3), with the same atoms and atom order as
            ``old_modes``.
        q_old (np.ndarray): Current excitation direction to transport (the
            corrected direction Q_corr), shape (n_atoms, 3), in the frame
            of new_coords. Rotated to the reference frame and normalized
            internally.
        old_coords (np.ndarray): Structure the old modes refer to, shape
            (n_atoms, 3), in Å.
        new_coords (np.ndarray): Structure the new modes were computed on,
            shape (n_atoms, 3), in Å.
        masses (np.ndarray, optional): Per-atom masses used to weight the
            Kabsch superposition, shape (n_atoms,), in amu. Defaults to
            uniform weights.
        alpha (float): Mixing factor in [0, 1]. 0 keeps Q, 1 uses entirely the
            transported direction Q_harm. Default: 1.0.
        _rotation (np.ndarray, optional): Internally supplied, checked Kabsch
            rotation when the reservoir needs to validate its overlap first.

    Returns:
        SubspaceResult: Final direction, harmonized basis and diagnostics
            (singular values, principal angles, Omega, rotation, matching
            coefficients). See ``SubspaceResult``.

    Raises:
        ValueError: If the arrays have inconsistent shapes or atoms, if
            M < m, if ``alpha`` is outside [0, 1], or if ``q_old`` has zero
            norm.
        RuntimeError: If alpha is positive and the projection of Q onto the
            harmonized subspace is numerically zero.

    Note:
        The harmonized basis is returned in the frame of ``old_coords``, not
        in the frame of ``new_coords``. The projection of Q can reduce its
        norm when part of Q lies outside the harmonized subspace; Q_harm is
        renormalized, so with ``alpha=1`` that component is discarded.
    """
    old_modes = np.asarray(old_modes, dtype=float)
    new_modes = np.asarray(new_modes, dtype=float)
    q_old = np.asarray(q_old, dtype=float)
    old_coords = np.asarray(old_coords, dtype=float)
    new_coords = np.asarray(new_coords, dtype=float)

    if old_modes.ndim != 3 or old_modes.shape[-1] != 3:
        raise ValueError("old_modes must have shape (m, n_atoms, 3)")
    if new_modes.ndim != 3 or new_modes.shape[-1] != 3:
        raise ValueError("new_modes must have shape (M, n_atoms, 3)")
    if old_modes.shape[1:] != new_modes.shape[1:]:
        raise ValueError(
            "old_modes and new_modes must contain the same atoms in the same order"
        )

    m = old_modes.shape[0]
    M = new_modes.shape[0]

    if M < m:
        raise ValueError(f"search subspace must satisfy M >= m; got M={M}, m={m}")
    if q_old.shape != old_modes.shape[1:]:
        raise ValueError("q_old must have shape (n_atoms, 3)")
    if old_coords.shape != q_old.shape or new_coords.shape != q_old.shape:
        raise ValueError("old_coords/new_coords must have shape (n_atoms, 3)")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    r = _rotation if _rotation is not None else kabsch_rotation(new_coords, old_coords, masses)
    new_modes_rot = new_modes @ r

    u, _ = _orthonormal_columns(old_modes)
    v, triangular = _orthonormal_columns(new_modes_rot)
    if np.linalg.matrix_rank(triangular) != M:
        raise ValueError("Search modes lose rank on the selected atoms")

    s = u.T @ v                           # (m, M)

    l, sigma, rt = np.linalg.svd(s, full_matrices=False)
    r_m = rt.T                            # (M, m)

    v_match = v @ r_m                     # (3N, m)
    v_harm = v_match @ l.T                # (3N, m)

    q0 = (q_old @ r).reshape(-1)
    q0_norm = np.linalg.norm(q0)
    if q0_norm < 1e-14:
        raise ValueError("q_old has zero norm")
    q0 /= q0_norm

    q_mix = q0
    if alpha > 0.0:
        q_transport = v_harm @ (v_harm.T @ q0)
        nt = np.linalg.norm(q_transport)
        if nt < 1e-12:
            raise RuntimeError(
                "transported Q is nearly zero: search subspace has insufficient overlap"
            )
        q_transport /= nt
        q_mix = (1.0 - alpha) * q0 + alpha * q_transport

    q_new = (q_mix / np.linalg.norm(q_mix)).reshape(q_old.shape)

    sigma_clip = np.clip(sigma, 0.0, 1.0)
    angles = np.degrees(np.arccos(sigma_clip))
    omega = float(np.mean(sigma_clip ** 2))

    modes_harm = v_harm.T.reshape((m,) + old_modes.shape[1:])

    return SubspaceResult(
        q_new=q_new,
        harmonized_modes=modes_harm,
        singular_values=sigma_clip,
        principal_angles_deg=angles,
        omega=omega,
        rotation=r,
        matching_coefficients=np.linalg.solve(triangular, r_m),
    )
